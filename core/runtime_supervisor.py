"""Host-side supervisor for managed native-inference workers (KTD8).

Launches ``python -m runtime_worker`` under an explicitly chosen interpreter,
performs the protocol handshake, drains both pipes on reader threads, bounds
every message, validates result paths against the task's staging directory,
and tears down the whole process tree on cancellation or shutdown. A worker
crash is contained: the supervisor raises :class:`WorkerCrashed` and the
caller's project stays untouched.

This module is Qt-free and imports no model runtimes.
"""

from __future__ import annotations

import atexit
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable
import uuid

from core.runtime_worker.protocol import (
    MAX_MESSAGE_BYTES, PROTOCOL_VERSION, WORKER_TYPES, ProtocolError, decode, encode,
)

logger = logging.getLogger(__name__)

DEFAULT_HANDSHAKE_TIMEOUT = 60.0
DEFAULT_CANCEL_GRACE = 3.0
DEFAULT_SHUTDOWN_GRACE = 3.0
MAX_STDERR_LINES = 2000


class WorkerError(RuntimeError):
    """Base class for supervisor failures."""


class WorkerCrashed(WorkerError):
    """The worker process exited while a task was outstanding."""

    def __init__(self, message: str, returncode: int | None, stderr_tail: str) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stderr_tail = stderr_tail


class WorkerProtocolViolation(WorkerError):
    """The worker sent something outside the bounded protocol."""


class WorkerTaskError(WorkerError):
    """The worker reported a task failure."""

    def __init__(self, message: str, kind: str) -> None:
        super().__init__(message)
        self.kind = kind


class WorkerCancelled(WorkerError):
    """The task was cancelled by the host."""


class WorkerUnavailable(WorkerError):
    """No interpreter or worker package could be resolved."""


class WorkerPollTimeout(WorkerError):
    """No message arrived within one polling interval (not a failure)."""


@dataclass(frozen=True)
class WorkerLaunch:
    """Everything needed to start a worker: an explicit interpreter, not the app binary."""

    interpreter: Path
    worker_root: Path
    """Directory containing the ``runtime_worker`` package."""
    package_paths: tuple[Path, ...] = ()
    """Managed package directories placed on the worker's ``PYTHONPATH``."""
    env: dict[str, str] = field(default_factory=dict)
    family: str = "default"
    engine_root: Path | None = None
    """Directory holding the ``core``/``models`` packages for isolated engine calls."""

    def command(self) -> list[str]:
        # -s: no user site-packages; -P: do not prepend cwd (the staging dir) to sys.path.
        command = [str(self.interpreter), "-X", "utf8", "-s", "-P"]
        if self.package_paths:
            # A managed interpreter launched from an AppImage can lose
            # PYTHONPATH. Pass the trusted roots as data, ahead of site packages.
            return [*command, "-c", (
                "import runpy, sys; sys.path[:0] = sys.argv[1:]; del sys.argv[1:]; "
                "runpy.run_module('runtime_worker', run_name='__main__', alter_sys=True)"
            ), *self._import_paths()]
        return [*command, "-m", "runtime_worker"]

    def _import_paths(self) -> list[str]:
        roots = [self.worker_root, self.engine_root, *self.package_paths]
        return list(dict.fromkeys(str(p) for p in roots if p is not None))

    def environment(self) -> dict[str, str]:
        env = {
            key: value for key, value in os.environ.items()
            if not key.startswith(("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"))
        }
        env.update(self.env)
        env["PYTHONPATH"] = os.pathsep.join(self._import_paths())
        env["SCENE_RIPPER_WORKER_PROCESS"] = "1"  # isolated() never re-forwards inside a worker
        env.update(_host_context_env())
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        # Never inherit credentials into workers; providers run in the host.
        for key in list(env):
            upper = key.upper()
            if (
                upper.endswith(("_API_KEY", "_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_CREDENTIALS", "_ACCESS_KEY_ID"))
                or upper.startswith(("AWS_", "AZURE_", "GOOGLE_APPLICATION"))
            ):
                env.pop(key, None)
        return env


def _host_context_env() -> dict[str, str]:
    """Hand the host's resolved settings, caches and binaries to the worker.

    A worker under the managed interpreter is not "frozen", so left alone it
    would derive source-mode config/model-cache paths and miss the bundled
    ffmpeg. Everything is passed explicitly and never includes credentials.
    """
    env: dict[str, str] = {}
    try:
        from core.settings import _get_config_path, load_settings

        settings = load_settings(read_keyring=False)
        env["SCENE_RIPPER_CONFIG"] = str(_get_config_path())
        env["SCENE_RIPPER_CACHE_DIR"] = str(settings.cache_dir)
        env["SCENE_RIPPER_MODEL_CACHE_DIR"] = str(settings.model_cache_dir)
    except Exception:  # noqa: BLE001 - settings problems must not prevent a worker launch
        pass
    try:
        from core.binary_resolver import find_binary

        for name in ("ffmpeg", "ffprobe"):
            path = find_binary(name)
            if path:
                env[f"SCENE_RIPPER_{name.upper()}"] = str(path)
        directories = [str(Path(p).parent) for p in (env.get("SCENE_RIPPER_FFMPEG"), env.get("SCENE_RIPPER_FFPROBE")) if p]
        if directories:
            env["PATH"] = os.pathsep.join(dict.fromkeys(directories + os.environ.get("PATH", "").split(os.pathsep)))
    except Exception:  # noqa: BLE001
        pass
    return env


def worker_package_root() -> Path:
    """Directory whose ``runtime_worker`` child is the worker package."""
    from core.paths import get_resource_path, is_frozen

    if is_frozen():
        staged = get_resource_path("runtime_worker_src")
        if (staged / "runtime_worker" / "__main__.py").is_file():
            return staged
    return Path(__file__).resolve().parent


def engine_package_root() -> Path | None:
    """Directory containing the ``core`` and ``models`` packages for isolated calls.

    Frozen builds stage them as source beside the worker package; source runs
    use the checkout. ``None`` when nothing importable is found (the worker
    then refuses ``analysis`` tasks with a dependency error, never a crash).
    """
    from core.paths import get_resource_path, is_frozen

    candidates = []
    if is_frozen():
        candidates.append(get_resource_path("runtime_worker_src"))
    candidates.append(Path(__file__).resolve().parent.parent)
    for candidate in candidates:
        if (candidate / "core" / "__init__.py").is_file() and (candidate / "models" / "__init__.py").is_file():
            return candidate
    return None


def resolve_worker_interpreter(*, ensure: bool = False) -> Path:
    """The explicit interpreter workers run under.

    Frozen apps use the managed python-build-standalone interpreter, never the
    frozen executable. Source runs use the current interpreter, which is a real
    Python. ``SCENE_RIPPER_WORKER_PYTHON`` overrides both (tests, CI).
    """
    override = os.environ.get("SCENE_RIPPER_WORKER_PYTHON")
    if override:
        path = Path(override)
        if not path.is_file():
            raise WorkerUnavailable(f"SCENE_RIPPER_WORKER_PYTHON does not exist: {path}")
        return path
    from core.paths import get_managed_python_dir, is_frozen

    if is_frozen():
        python_dir = get_managed_python_dir()
        candidate = python_dir / ("python.exe" if sys.platform == "win32" else "bin/python3")
        if candidate.is_file():
            return candidate
        if ensure:
            from core.dependency_manager import ensure_python

            return Path(ensure_python())
        raise WorkerUnavailable("Managed Python runtime is not installed; install a native feature first")
    if getattr(sys, "frozen", False):
        raise WorkerUnavailable("Frozen executable cannot host workers")
    return Path(sys.executable)


def managed_interpreter_path() -> Path | None:
    from core.paths import get_managed_python_dir

    candidate = get_managed_python_dir() / ("python.exe" if sys.platform == "win32" else "bin/python3")
    return candidate if candidate.is_file() else None


def default_launch(
    family: str = "default", *, ensure_interpreter: bool = False, staged_paths: tuple[Path, ...] = (),
) -> WorkerLaunch:
    """Pair an interpreter with the package directories built for it.

    Managed package directories are compiled against the managed Python; they
    are placed on the worker path only when that interpreter runs the worker.
    A source-mode worker under the developer's interpreter uses that
    environment's packages instead of shadowing them with incompatible builds.
    ``staged_paths`` are not-yet-promoted install directories (built by the
    managed pip) that a health-check worker must see ahead of the live ones.
    """
    from core.paths import get_managed_package_search_paths

    interpreter = resolve_worker_interpreter(ensure=ensure_interpreter)
    managed = managed_interpreter_path()
    managed_paths = tuple(path for path in get_managed_package_search_paths() if path.is_dir())
    staged = tuple(path for path in staged_paths if path.is_dir())
    if (
        managed is not None
        and not os.environ.get("SCENE_RIPPER_WORKER_PYTHON")
        and interpreter.resolve() != managed.resolve()
        and (staged or _runtime_lives_in_managed_packages(family, managed_paths))
    ):
        # Source runs (and the AppImage) install on-demand runtimes with the managed
        # pip; those wheels belong to the managed interpreter, so it hosts the worker.
        interpreter = managed
    packages: tuple[Path, ...] = ()
    if managed is not None and interpreter.resolve() == managed.resolve():
        packages = staged + managed_paths
    return WorkerLaunch(
        interpreter=interpreter,
        worker_root=worker_package_root(),
        package_paths=packages,
        family=family,
        engine_root=engine_package_root(),
    )


def _runtime_lives_in_managed_packages(family: str, managed_paths: tuple[Path, ...]) -> bool:
    """Whether the family's runtime module resolves from a managed package directory."""
    import importlib.machinery
    import importlib.util

    from core.runtime_profiles import family_probe_module

    module = family_probe_module(family)
    if module is None or not managed_paths:
        return False
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        spec = None
    if spec is None:
        # Standalone pip can install wheels outside the host's import path.
        # Probe their location without importing native code into the host.
        spec = importlib.machinery.PathFinder.find_spec(module, [str(p) for p in managed_paths])
    origin = Path(spec.origin).resolve() if spec is not None and spec.origin else None
    if origin is None:
        return False
    return any(root.resolve() in origin.parents for root in managed_paths)


def _terminate_tree(process: subprocess.Popen, grace: float) -> None:
    """Terminate the worker and everything it spawned (POSIX session / Windows tree)."""
    if process.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(
                ["taskkill", "/T", "/F", "/PID", str(process.pid)],
                capture_output=True, timeout=grace + 5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000),
            )
        else:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                process.wait(timeout=grace)
                return
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
        process.wait(timeout=grace + 5)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("Worker %s did not exit cleanly: %s", process.pid, exc)
        try:
            process.kill()
        except OSError:
            pass


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=True).relative_to(root.resolve())
    except (OSError, ValueError):
        return False
    return True


def validate_result_paths(result: Any, staging_dir: Path, allowed_roots: tuple[Path, ...] = ()) -> None:
    """Reject any path-like value that points outside the task's staging directory.

    ``allowed_roots`` are directories the host itself named in the task
    arguments (an ``output_dir`` for stems, for example); the worker may
    report files it wrote there.
    """
    roots = (staging_dir, *allowed_roots)
    if isinstance(result, dict):
        for key, value in result.items():
            if isinstance(value, str) and (key.endswith("_path") or key == "path"):
                candidate = Path(value)
                if not candidate.is_absolute() or not any(_within(candidate, root) for root in roots):
                    raise WorkerProtocolViolation(f"Result path {value!r} is outside the worker staging directory")
            else:
                validate_result_paths(value, staging_dir, allowed_roots)
    elif isinstance(result, list):
        for item in result:
            validate_result_paths(item, staging_dir, allowed_roots)




class ManagedWorker:
    """One warm worker process for a runtime family."""

    def __init__(
        self,
        launch: WorkerLaunch,
        *,
        staging_root: Path | None = None,
        handshake_timeout: float = DEFAULT_HANDSHAKE_TIMEOUT,
        allow_test_tasks: bool = False,
    ) -> None:
        self.launch = launch
        self.worker_id = uuid.uuid4().hex
        self.staging_dir = Path(staging_root or tempfile.mkdtemp(prefix="scene-ripper-worker-")) / self.worker_id
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        self._owns_staging_root = staging_root is None
        self._handshake_timeout = handshake_timeout
        self._allow_test_tasks = allow_test_tasks
        self._process: subprocess.Popen | None = None
        self._inbox: "queue.Queue[dict[str, Any] | Exception | None]" = queue.Queue()
        self._stderr: list[str] = []
        self._lock = threading.Lock()
        self.capabilities: tuple[str, ...] = ()
        self.python: str | None = None
        self.pid: int | None = None

    # -- lifecycle -----------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def start(self) -> None:
        if not (self.launch.worker_root / "runtime_worker" / "__main__.py").is_file():
            raise WorkerUnavailable(f"Worker package missing under {self.launch.worker_root}")
        if not self.launch.interpreter.is_file():
            raise WorkerUnavailable(f"Worker interpreter missing: {self.launch.interpreter}")
        popen_kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
        else:
            popen_kwargs["start_new_session"] = True  # own process group for tree teardown
        try:
            self._process = subprocess.Popen(
                self.launch.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                cwd=str(self.staging_dir), env=self.launch.environment(), **popen_kwargs,
            )
        except OSError as exc:
            raise WorkerUnavailable(f"Could not launch worker: {exc}") from exc
        threading.Thread(target=self._drain_stdout, daemon=True, name=f"worker-stdout-{self.launch.family}").start()
        threading.Thread(target=self._drain_stderr, daemon=True, name=f"worker-stderr-{self.launch.family}").start()
        try:
            self._send({
                "type": "hello", "protocol": PROTOCOL_VERSION, "worker_id": self.worker_id,
                "staging_dir": str(self.staging_dir), "allow_test_tasks": self._allow_test_tasks,
            })
            try:
                message = self._next(self._handshake_timeout)
            except WorkerPollTimeout as exc:
                raise WorkerError(f"Worker did not answer the handshake within {self._handshake_timeout}s") from exc
            if message.get("type") == "error":
                raise WorkerProtocolViolation(f"Worker refused handshake: {message.get('error')}")
            if message.get("type") != "ready":
                raise WorkerProtocolViolation(f"Expected ready, got {message.get('type')!r}")
            if message.get("protocol") != PROTOCOL_VERSION:
                raise WorkerProtocolViolation(
                    f"Worker protocol {message.get('protocol')!r} differs from host {PROTOCOL_VERSION}"
                )
        except Exception:
            # Every failed handshake tears down the interpreter and its staging root.
            self.close()
            raise
        self.capabilities = tuple(str(c) for c in message.get("capabilities", []))
        self.python = message.get("python")
        self.pid = message.get("pid")

    def close(self, grace: float = DEFAULT_SHUTDOWN_GRACE) -> None:
        process = self._process
        if process is None:
            return
        if process.poll() is None:
            try:
                self._send({"type": "shutdown"})
                process.wait(timeout=grace)
            except (WorkerError, subprocess.TimeoutExpired, OSError):
                _terminate_tree(process, grace)
        self._process = None
        if self._owns_staging_root:
            shutil.rmtree(self.staging_dir.parent, ignore_errors=True)

    def __enter__(self) -> "ManagedWorker":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    # -- transport -----------------------------------------------------------

    def _send(self, message: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.stdin is None or process.poll() is not None:
            raise WorkerCrashed("Worker is not running", process.returncode if process else None, self.stderr_tail())
        try:
            with self._lock:
                process.stdin.write(encode(message))
                process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            raise WorkerCrashed(f"Worker pipe closed: {exc}", process.poll(), self.stderr_tail()) from exc

    def _drain_stdout(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        stream = process.stdout
        while True:
            line = stream.readline(MAX_MESSAGE_BYTES + 1)
            if not line:
                self._inbox.put(None)
                return
            if not line.endswith(b"\n") and len(line) <= MAX_MESSAGE_BYTES:
                # A short partial line means the worker died mid-write: report the
                # crash (with its exit code and stderr) rather than an oversize violation.
                self._inbox.put(None)
                return
            if len(line) > MAX_MESSAGE_BYTES:
                self._inbox.put(WorkerProtocolViolation(f"Worker sent a line over {MAX_MESSAGE_BYTES} bytes"))
                # Skip the remainder of the oversized line without buffering it.
                while line and not line.endswith(b"\n"):
                    line = stream.readline(MAX_MESSAGE_BYTES + 1)
                continue
            try:
                self._inbox.put(decode(line, expected_types=WORKER_TYPES))
            except ProtocolError as exc:
                self._inbox.put(WorkerProtocolViolation(str(exc)))
            except Exception as exc:  # noqa: BLE001 - the reader thread must never die silently
                self._inbox.put(WorkerProtocolViolation(f"Unreadable worker output: {type(exc).__name__}"))

    def _drain_stderr(self) -> None:
        process = self._process
        assert process is not None and process.stderr is not None
        stream = process.stderr
        try:
            for raw in stream:
                text = raw.decode("utf-8", "replace").rstrip()
                logger.debug("worker[%s] %s", self.worker_id[:8], text)
                with self._lock:
                    self._stderr.append(text)
                    if len(self._stderr) > MAX_STDERR_LINES:
                        del self._stderr[: len(self._stderr) - MAX_STDERR_LINES]
        except (OSError, ValueError) as exc:
            logger.debug("worker[%s] stderr drain stopped: %s", self.worker_id[:8], exc)
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def stderr_tail(self, lines: int = 20) -> str:
        with self._lock:
            return "\n".join(self._stderr[-lines:])

    def _next(self, timeout: float | None) -> dict[str, Any]:
        deadline = time.monotonic() + timeout if timeout is not None else None
        while True:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            try:
                item = self._inbox.get(timeout=min(remaining, 0.5) if remaining is not None else 0.5)
            except queue.Empty:
                if deadline is not None and time.monotonic() >= deadline:
                    raise WorkerPollTimeout("Timed out waiting for the worker")
                if not self.alive and self._inbox.empty():
                    raise WorkerCrashed(
                        "Worker exited unexpectedly", self._process.returncode if self._process else None, self.stderr_tail(),
                    )
                continue
            if item is None:
                raise WorkerCrashed(
                    "Worker closed its output", self._process.returncode if self._process else None, self.stderr_tail(),
                )
            if isinstance(item, Exception):
                raise item
            return item

    # -- tasks ---------------------------------------------------------------

    def run(
        self,
        kind: str,
        args: dict[str, Any],
        *,
        cancel_event: threading.Event | None = None,
        progress: Callable[[float, str], None] | None = None,
        timeout: float | None = None,
        cancel_grace: float = DEFAULT_CANCEL_GRACE,
    ) -> dict[str, Any]:
        """Run one task; results are validated against this task's staging directory."""
        if not self.alive:
            raise WorkerCrashed("Worker is not running", self._process.returncode if self._process else None, self.stderr_tail())
        task_id = uuid.uuid4().hex
        task_staging = self.staging_dir / task_id
        task_staging.mkdir(parents=True, exist_ok=True)  # host-owned; the worker writes inside it
        self._send({"type": "task", "id": task_id, "kind": kind, "args": json.loads(json.dumps(args))})
        cancel_sent_at: float | None = None
        deadline = time.monotonic() + timeout if timeout is not None else None
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set() and cancel_sent_at is None:
                    cancel_sent_at = time.monotonic()
                    try:
                        self._send({"type": "cancel", "id": task_id})
                    except WorkerCrashed:
                        raise WorkerCancelled("Task cancelled")
                if cancel_sent_at is not None and time.monotonic() - cancel_sent_at > cancel_grace:
                    process = self._process
                    if process is not None:
                        _terminate_tree(process, cancel_grace)
                    raise WorkerCancelled("Task cancelled; worker terminated after grace period")
                if deadline is not None and time.monotonic() > deadline:
                    process = self._process
                    if process is not None:
                        _terminate_tree(process, cancel_grace)
                    raise WorkerError(
                        f"Task {kind} timed out after {timeout}s; worker terminated. "
                        f"Worker stderr tail: {self.stderr_tail() or '(none)'}"
                    )
                try:
                    message = self._next(0.25)
                except WorkerPollTimeout:
                    continue
                except WorkerCrashed as exc:
                    if cancel_sent_at is not None:
                        raise WorkerCancelled("Task cancelled") from exc
                    raise
                if message.get("id") not in (task_id, None):
                    continue  # stale message from an earlier task
                kind_ = message["type"]
                if kind_ == "progress":
                    if progress is not None:
                        try:
                            progress(float(message.get("fraction", 0.0)), str(message.get("message", "")))
                        except Exception:
                            # A failing observer must not abandon an in-flight task.
                            if cancel_sent_at is None:
                                cancel_sent_at = time.monotonic()
                                self._send({"type": "cancel", "id": task_id})
                            raise
                elif kind_ == "result":
                    if cancel_sent_at is not None:
                        raise WorkerCancelled("Task cancelled before its result was accepted")
                    result = message.get("result")
                    if not isinstance(result, dict):
                        raise WorkerProtocolViolation("Task result must be an object")
                    if kind == "analysis":
                        value_path = result.get("value_path")
                        if "value_path" in result and not isinstance(value_path, str):
                            raise WorkerProtocolViolation(
                                "Analysis value_path must be an absolute staged path"
                            )
                        if isinstance(value_path, str):
                            validate_result_paths({"value_path": value_path}, task_staging)
                            path = Path(value_path)
                            try:
                                result["value"] = json.loads(path.read_text(encoding="utf-8"))
                            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                                raise WorkerProtocolViolation(
                                    f"Could not decode staged analysis payload: {exc}"
                                ) from exc
                            finally:
                                try:
                                    path.unlink()
                                except OSError:
                                    pass
                            result.pop("value_path", None)
                    else:
                        validate_result_paths(result, task_staging)
                    return result
                elif kind_ == "cancelled":
                    raise WorkerCancelled("Task cancelled")
                elif kind_ == "error":
                    error = WorkerTaskError(str(message.get("error")), str(message.get("kind", "task")))
                    error.executions = list(message.get("executions") or [])  # type: ignore[attr-defined]
                    raise error
        except WorkerProtocolViolation:
            # A worker that breaks the protocol is not trusted with further tasks.
            process = self._process
            if process is not None:
                _terminate_tree(process, cancel_grace)
            raise

    def task_staging(self, result: dict[str, Any]) -> Path | None:
        path = result.get("result_path")
        return Path(path).parent if isinstance(path, str) else None


class RuntimeSupervisor:
    """One warm worker per runtime family, serialized per family."""

    def __init__(self, *, staging_root: Path | None = None, allow_test_tasks: bool = False) -> None:
        self._workers: dict[str, ManagedWorker] = {}
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self._staging_root = staging_root
        self._allow_test_tasks = allow_test_tasks
        self.launch_factory: Callable[[str], WorkerLaunch] = default_launch

    def worker(self, family: str = "default") -> ManagedWorker:
        with self._guard:
            worker = self._workers.get(family)
            if worker is not None and not worker.alive:
                worker.close()  # reap the dead process and its staging before replacing it
                worker = None
            if worker is None:
                worker = ManagedWorker(
                    self.launch_factory(family), staging_root=self._staging_root,
                    allow_test_tasks=self._allow_test_tasks,
                )
                worker.start()
                self._workers[family] = worker
            self._locks.setdefault(family, threading.Lock())
            return worker

    def _family_lock(self, family: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault(family, threading.Lock())

    def run(self, family: str, kind: str, args: dict[str, Any], **options: Any) -> dict[str, Any]:
        """Run one task on the family's worker; accelerator access is serialized per family.

        The worker is resolved inside the family lock, so callers queued behind a
        crash get a fresh worker instead of the retired one.
        """
        family_lock = self._family_lock(family)
        cancel_event = options.get("cancel_event")
        if cancel_event is None:
            family_lock.acquire()
        else:
            while not cancel_event.is_set():
                if family_lock.acquire(timeout=0.05):
                    break
            else:
                raise WorkerCancelled("Task cancelled while waiting for the runtime family")
        try:
            if cancel_event is not None and cancel_event.is_set():
                raise WorkerCancelled("Task cancelled before worker dispatch")
            worker = self.worker(family)
            try:
                return worker.run(kind, args, **options)
            except (WorkerCrashed, WorkerProtocolViolation):
                with self._guard:
                    if self._workers.get(family) is worker:
                        worker.close()
                        self._workers.pop(family, None)
                raise
        finally:
            family_lock.release()

    def restart_family(self, family: str) -> None:
        """Retire the family's warm worker so the next task starts a fresh one.

        Required after installing or repairing packages: a running worker keeps
        the old modules loaded and would never see the new install.
        """
        with self._family_lock(family):
            with self._guard:
                worker = self._workers.pop(family, None)
            if worker is not None:
                worker.close()

    def shutdown(self) -> None:
        with self._guard:
            workers = list(self._workers.values())
            self._workers.clear()
        for worker in workers:
            worker.close()


_default: RuntimeSupervisor | None = None
_default_lock = threading.Lock()


def default_supervisor() -> RuntimeSupervisor:
    global _default
    with _default_lock:
        if _default is None:
            _default = RuntimeSupervisor()
        return _default


def shutdown_default_supervisor() -> None:
    global _default
    with _default_lock:
        supervisor, _default = _default, None
    if supervisor is not None:
        supervisor.shutdown()


atexit.register(shutdown_default_supervisor)
