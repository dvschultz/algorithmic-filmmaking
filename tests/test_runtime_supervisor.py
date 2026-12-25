"""Supervisor: crash containment, cancellation with tree teardown, bounded protocol, staging."""

import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from core.runtime_supervisor import (
    ManagedWorker, RuntimeSupervisor, WorkerCancelled, WorkerCrashed, WorkerError, WorkerLaunch,
    WorkerProtocolViolation, WorkerTaskError, WorkerUnavailable, default_launch, validate_result_paths,
)

WORKER_ROOT = Path(__file__).resolve().parents[1] / "core"


def _launch() -> WorkerLaunch:
    return WorkerLaunch(interpreter=Path(sys.executable), worker_root=WORKER_ROOT, family="test")


@pytest.fixture
def supervisor(tmp_path):
    sup = RuntimeSupervisor(staging_root=tmp_path / "staging", allow_test_tasks=True)
    sup.launch_factory = lambda family: _launch()
    yield sup
    sup.shutdown()


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_handshake_reports_interpreter_and_capabilities(supervisor):
    worker = supervisor.worker("test")
    assert worker.alive and worker.python and worker.pid
    assert "transcribe" in worker.capabilities
    assert supervisor.run("test", "echo", {"value": {"n": 1}})["echo"] == {"n": 1}


def test_analysis_payload_reference_cannot_escape_its_task_staging(tmp_path, monkeypatch):
    """An analysis envelope is untrusted until its payload path is contained."""
    from types import SimpleNamespace

    victim = tmp_path / "unrelated.json"
    victim.write_text('{"private": true}', encoding="utf-8")
    worker = ManagedWorker(_launch(), staging_root=tmp_path / "staging")
    worker._process = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(worker, "_send", lambda *args: None)
    monkeypatch.setattr(
        worker,
        "_next",
        lambda *args: {"type": "result", "result": {"value_path": str(victim)}},
    )
    monkeypatch.setattr("core.runtime_supervisor._terminate_tree", lambda *args: None)

    with pytest.raises(WorkerProtocolViolation, match="outside"):
        worker.run("analysis", {"call": "embeddings.thumbnails", "kwargs": {}})

    assert victim.read_text(encoding="utf-8") == '{"private": true}'


@pytest.mark.parametrize("value_path", [None, 12, {}, []])
def test_analysis_payload_reference_must_be_a_string_path(tmp_path, monkeypatch, value_path):
    from types import SimpleNamespace

    worker = ManagedWorker(_launch(), staging_root=tmp_path / "staging")
    worker._process = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(worker, "_send", lambda *args: None)
    monkeypatch.setattr(
        worker,
        "_next",
        lambda *args: {"type": "result", "result": {"value_path": value_path}},
    )
    monkeypatch.setattr("core.runtime_supervisor._terminate_tree", lambda *args: None)

    with pytest.raises(WorkerProtocolViolation, match="must be"):
        worker.run("analysis", {"call": "embeddings.thumbnails", "kwargs": {}})


def test_analysis_value_keeps_engine_output_paths(tmp_path, monkeypatch):
    """Engine data may name a host-approved output directory, as stems do."""
    from types import SimpleNamespace

    output = tmp_path / "stems" / "vocals.wav"
    worker = ManagedWorker(_launch(), staging_root=tmp_path / "staging")
    worker._process = SimpleNamespace(poll=lambda: None)
    monkeypatch.setattr(worker, "_send", lambda *args: None)
    monkeypatch.setattr(
        worker,
        "_next",
        lambda *args: {
            "type": "result",
            "result": {"value": {"vocals": str(output)}},
        },
    )

    result = worker.run(
        "analysis",
        {"call": "audio.separate_stems", "kwargs": {"output_dir": str(output.parent)}},
    )

    assert result == {"value": {"vocals": str(output)}}


# Scenario 1: a crash is contained and the host keeps editing/saving.

def test_worker_crash_is_contained_and_project_edits_continue(supervisor, tmp_path):
    from core.project import Project
    from models.clip import Clip, Source

    project = Project(sources=[Source(id="s", file_path=tmp_path / "v.mp4", fps=30, duration_seconds=5)],
                      clips=[Clip(id="c", source_id="s", start_frame=0, end_frame=30)])
    first = supervisor.worker("test")
    with pytest.raises(WorkerCrashed) as info:
        supervisor.run("test", "crash", {"code": 3})
    assert not first.alive
    assert info.value.returncode in (3, None)
    # The host is unaffected: edit and save the project.
    project.add_to_sequence(["c"])
    assert project.save(tmp_path / "after-crash.sceneripper")
    # A fresh worker is spawned transparently for the next task.
    second = supervisor.worker("test")
    assert second is not first and supervisor.run("test", "echo", {"value": 1})["echo"] == 1


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_worker_exit_during_a_task_surfaces_as_a_crash_not_a_hang(supervisor):
    worker = supervisor.worker("test")
    started = threading.Event()

    def kill_soon():
        started.wait(5)
        time.sleep(0.3)
        os.kill(worker.pid, signal.SIGKILL)

    threading.Thread(target=kill_soon, daemon=True).start()
    started.set()
    with pytest.raises(WorkerCrashed):
        supervisor.run("test", "sleep", {"seconds": 30})


# Scenario 2: cancellation of a blocked task terminates the process tree after a grace period.

@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process-group teardown")
def test_cancelling_a_blocked_task_kills_the_worker_tree_after_grace(supervisor, tmp_path):
    worker = supervisor.worker("test")
    cancel = threading.Event()
    threading.Timer(0.5, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(WorkerCancelled, match="grace"):
        supervisor.run(
            "test", "sleep", {"seconds": 60, "ignore_cancel": True, "spawn_child": True},
            cancel_event=cancel, cancel_grace=1.0,
        )
    elapsed = time.monotonic() - started
    assert elapsed >= 1.0  # grace elapsed before teardown; no upper bound to stay CI-safe
    child_files = list(worker.staging_dir.glob("*/child_pid"))
    assert child_files, "child process was not recorded"
    child_pid = int(child_files[0].read_text())
    deadline = time.monotonic() + 5
    while _pid_alive(child_pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not _pid_alive(child_pid), "child FFmpeg-style process survived cancellation"
    assert not worker.alive


def test_cooperative_cancellation_returns_promptly(supervisor):
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(WorkerCancelled):
        supervisor.run("test", "sleep", {"seconds": 60}, cancel_event=cancel, cancel_grace=5.0)
    assert time.monotonic() - started < 3.0
    assert supervisor.worker("test").alive  # cooperative cancel keeps the warm worker


def test_cancelled_caller_stops_waiting_for_busy_family_without_touching_worker(monkeypatch):
    cancel = threading.Event()
    holder_started = threading.Event()
    release_holder = threading.Event()
    sup = RuntimeSupervisor()
    family_lock = sup._family_lock("vision")
    worker_calls = []
    terminations = []
    monkeypatch.setattr(sup, "worker", lambda family: worker_calls.append(family))
    monkeypatch.setattr("core.runtime_supervisor._terminate_tree", lambda *args: terminations.append(args))

    def hold_family():
        with family_lock:
            holder_started.set()
            release_holder.wait(5)

    holder = threading.Thread(target=hold_family)
    holder.start()
    assert holder_started.wait(2)

    outcome = []

    def queue_call():
        try:
            sup.run("vision", "probe", {"module": "torch"}, cancel_event=cancel)
        except Exception as exc:  # capture the caller-thread outcome
            outcome.append(exc)

    queued = threading.Thread(target=queue_call)
    queued.start()
    cancel.set()
    queued.join(1)
    try:
        assert not queued.is_alive(), "cancelled caller remained blocked on the family lock"
        assert len(outcome) == 1 and isinstance(outcome[0], WorkerCancelled)
        assert worker_calls == []  # a pre-dispatch cancellation must not resolve or launch a worker
        assert terminations == []  # the task holding the family remains untouched
    finally:
        release_holder.set()
        holder.join(2)


def test_pre_cancelled_caller_does_not_launch_worker(monkeypatch):
    cancel = threading.Event()
    cancel.set()
    sup = RuntimeSupervisor()
    worker_calls = []
    monkeypatch.setattr(sup, "worker", lambda family: worker_calls.append(family))

    with pytest.raises(WorkerCancelled, match="cancelled"):
        sup.run("vision", "probe", {"module": "torch"}, cancel_event=cancel)

    assert worker_calls == []


# Scenario 3: protocol mismatch, truncated/excessive/malformed output fail the job without data.

def test_protocol_mismatch_is_refused(tmp_path, monkeypatch):
    import core.runtime_supervisor as module

    monkeypatch.setattr(module, "PROTOCOL_VERSION", 99)
    worker = ManagedWorker(_launch(), staging_root=tmp_path, allow_test_tasks=True)
    with pytest.raises(WorkerProtocolViolation, match="Protocol"):
        worker.start()
    worker.close()


def test_excessive_and_malformed_output_fail_the_task_without_a_result(supervisor):
    with pytest.raises(WorkerTaskError, match="exceeds"):
        supervisor.run("test", "big_output", {"size": 2_000_000})
    # Stray prints (library progress bars, print() in engine code) are rerouted
    # to stderr inside the worker, so they can no longer corrupt the protocol.
    assert supervisor.run("test", "raw_stdout", {}) == {"ok": True}
    assert supervisor.run("test", "echo", {"value": "again"})["echo"] == "again"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_truncated_output_from_a_dying_worker_is_a_crash(supervisor):
    worker = supervisor.worker("test")
    threading.Timer(0.2, lambda: os.kill(worker.pid, signal.SIGKILL)).start()
    with pytest.raises(WorkerCrashed):
        supervisor.run("test", "sleep", {"seconds": 10})


def test_task_timeout_terminates_the_worker(supervisor):
    with pytest.raises(WorkerError, match="timed out"):
        supervisor.run("test", "sleep", {"seconds": 60, "ignore_cancel": True}, timeout=0.5, cancel_grace=0.5)


# Scenario 5: results outside staging are rejected; installs only via allowlisted profiles.

def test_result_paths_outside_staging_are_rejected(supervisor, tmp_path):
    with pytest.raises(WorkerProtocolViolation, match="outside"):
        supervisor.run("test", "escape_staging", {"path": "/etc/passwd"})
    staging = tmp_path / "s"
    staging.mkdir()
    (staging / "ok.json").write_text("{}")
    validate_result_paths({"result_path": str(staging / "ok.json"), "nested": [{"path": str(staging / "ok.json")}]}, staging)
    with pytest.raises(WorkerProtocolViolation):
        validate_result_paths({"result_path": str(staging / ".." / "ok.json")}, staging)
    with pytest.raises(WorkerProtocolViolation):
        validate_result_paths({"result_path": "relative.json"}, staging)
    link = staging / "link.json"
    if not sys.platform.startswith("win"):
        link.symlink_to(tmp_path / "outside.json")
        (tmp_path / "outside.json").write_text("{}")
        with pytest.raises(WorkerProtocolViolation):
            validate_result_paths({"result_path": str(link)}, staging)


def test_install_requests_cannot_name_packages_or_executables(monkeypatch, app_support):
    from core import runtime_profiles

    calls = []
    monkeypatch.setattr(
        "core.feature_registry.install_for_feature",
        lambda name, cb=None, **_kwargs: calls.append(name) or True,
    )
    monkeypatch.setattr("core.feature_registry.check_feature", lambda name: (True, []))
    monkeypatch.setattr(
        runtime_profiles,
        "probe_profile_runtime",
        lambda _profile_id: {"healthy": True},
    )
    for bad in ("torch", "/usr/bin/python", "http://evil/pkg.whl", "transcribe; rm -rf /", None, 3):
        with pytest.raises(ValueError, match="Unknown runtime profile"):
            runtime_profiles.install_profile(bad)
    status = runtime_profiles.install_profile("transcription-whisper", staged=False)
    assert status["success"] and calls == ["worker_engine", "transcribe"]
    assert runtime_profiles.profile_status("transcription-whisper")["task_kinds"] == ["transcribe"]


# U14: staged installs promote only after a worker health check; failures keep the old runtime.

@pytest.fixture
def app_support(monkeypatch, tmp_path):
    root = tmp_path / "support"
    monkeypatch.setenv("SCENE_RIPPER_APP_SUPPORT_DIR", str(root))  # belt: real installs can never touch ~/Library
    monkeypatch.setattr("core.paths.get_app_support_dir", lambda: root)
    monkeypatch.setattr("core.feature_registry.check_feature", lambda name: (True, []))
    return root


def _staged_ok(profile, staged_paths=()):
    """A health check that imported the runtime from the staged directory (or the live one)."""
    root = staged_paths[0] if staged_paths else Path("/live")
    return {"ok": True, "file": str(root / "faster_whisper" / "__init__.py")}


def _fake_stage(marker: str, *, succeed: bool = True):
    def stage(name, target_dir, progress_callback=None, cancel_event=None):
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / marker).write_text(name)
        if progress_callback:
            progress_callback(1.0, "staged")
        return succeed
    return stage


def test_staged_install_promotes_after_health_check_and_never_imports_in_host(monkeypatch, app_support):
    from core import runtime_profiles

    probes = []
    monkeypatch.setattr("core.feature_registry.stage_feature_packages", _fake_stage("new.txt"))
    monkeypatch.setattr(
        runtime_profiles, "probe_profile_runtime",
        lambda profile, staged_paths=(): probes.append(tuple(staged_paths)) or {
            "ok": True, "python": "managed", "file": str(staged_paths[0] / "faster_whisper" / "__init__.py"),
        },
    )
    path_before, modules_before = list(sys.path), set(sys.modules)
    result = runtime_profiles.install_profile("transcription-whisper")
    assert result["success"] and result["health"]["ok"]
    promoted = Path(result["promoted_dir"])
    assert promoted.parent == app_support / "packages-overlays" and promoted.name.endswith("-transcription-whisper")
    assert (promoted / "new.txt").read_text() == "transcribe"
    assert probes and probes[0][0].parent == app_support / "packages-staging"  # probed before promotion
    assert not (app_support / "packages-staging" / promoted.name).exists()
    # The host may learn the new search path (isolation-off callers) but never imports the runtime.
    assert all(Path(entry).is_relative_to(app_support) for entry in sys.path if entry not in path_before)
    assert "faster_whisper" not in (set(sys.modules) - modules_before)
    assert runtime_profiles.profile_overlays("transcription-whisper") == [promoted]


def test_failed_health_check_or_cancel_keeps_previous_runtime(monkeypatch, app_support):
    from threading import Event

    from core import runtime_profiles

    monkeypatch.setattr("core.feature_registry.stage_feature_packages", _fake_stage("v1.txt"))
    monkeypatch.setattr(runtime_profiles, "probe_profile_runtime", _staged_ok)
    first = runtime_profiles.install_profile("transcription-whisper")
    previous = Path(first["promoted_dir"])

    monkeypatch.setattr("core.feature_registry.stage_feature_packages", _fake_stage("v2.txt"))
    monkeypatch.setattr(
        runtime_profiles, "probe_profile_runtime",
        lambda profile, staged_paths=(): (_ for _ in ()).throw(RuntimeError("ctranslate2 has no StorageView")),
    )
    broken = runtime_profiles.install_profile("transcription-whisper")
    assert not broken["success"] and "previous runtime kept" in broken["error"]
    assert runtime_profiles.profile_overlays("transcription-whisper") == [previous] and previous.is_dir()
    assert not any((app_support / "packages-staging").iterdir())

    cancel = Event()
    cancel.set()
    monkeypatch.setattr("core.feature_registry.stage_feature_packages", _fake_stage("v3.txt", succeed=False))
    cancelled = runtime_profiles.install_profile("transcription-whisper", cancel_event=cancel)
    assert cancelled["cancelled"] and not cancelled["success"]
    assert runtime_profiles.profile_overlays("transcription-whisper") == [previous]

    monkeypatch.setattr("core.feature_registry.stage_feature_packages", _fake_stage("v4.txt", succeed=False))
    failed = runtime_profiles.install_profile("transcription-whisper")
    assert failed["failed_features"] == ["worker_engine", "transcribe"] and not failed["success"]
    assert runtime_profiles.profile_overlays("transcription-whisper") == [previous]


def test_rollback_removes_only_the_newest_overlay(monkeypatch, app_support):
    from core import runtime_profiles

    monkeypatch.setattr(runtime_profiles, "probe_profile_runtime", _staged_ok)
    overlays = []
    for marker in ("v1.txt", "v2.txt"):
        monkeypatch.setattr("core.feature_registry.stage_feature_packages", _fake_stage(marker))
        monkeypatch.setattr(runtime_profiles.time, "time", lambda m=marker: 1_700_000_000 + int(m[1]))
        overlays.append(Path(runtime_profiles.install_profile("transcription-whisper")["promoted_dir"]))
    assert runtime_profiles.profile_overlays("transcription-whisper") == overlays[::-1]
    rolled = runtime_profiles.rollback_profile("transcription-whisper")
    assert rolled["success"] and rolled["removed"] == str(overlays[1]) and rolled["health"]["ok"]
    assert runtime_profiles.profile_overlays("transcription-whisper") == [overlays[0]]
    runtime_profiles.rollback_profile("transcription-whisper")
    assert runtime_profiles.rollback_profile("transcription-whisper")["success"] is False


def test_staged_probe_launches_a_worker_that_sees_the_staged_directory_first(monkeypatch, tmp_path):
    from core import runtime_supervisor

    managed = tmp_path / "managed-python"
    managed.write_text("")
    monkeypatch.setattr(runtime_supervisor, "managed_interpreter_path", lambda: managed)
    monkeypatch.setattr(runtime_supervisor, "resolve_worker_interpreter", lambda ensure=False: Path(sys.executable))
    monkeypatch.setattr("core.paths.get_managed_package_search_paths", lambda: [tmp_path / "packages"])
    (tmp_path / "packages").mkdir()
    staged = tmp_path / "staging" / "overlay-1-transcription-whisper"
    staged.mkdir(parents=True)
    monkeypatch.delenv("SCENE_RIPPER_WORKER_PYTHON", raising=False)
    launch = runtime_supervisor.default_launch("transcription", staged_paths=(staged,))
    assert launch.interpreter == managed  # managed pip built the staged wheels
    assert launch.package_paths == (staged, tmp_path / "packages")


# Launch resolution: explicit interpreters only, credentials never inherited.

def test_launch_uses_explicit_interpreter_and_strips_credentials(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "secret")
    monkeypatch.setenv("GROQ_TOKEN", "secret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/creds.json")
    monkeypatch.setenv("FAL_KEY", "secret")
    monkeypatch.setenv("HF_HOME", "/models")
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    launch = _launch()
    env = launch.environment()
    for name in ("OPENAI_API_KEY", "GROQ_TOKEN", "AWS_SECRET_ACCESS_KEY", "GOOGLE_APPLICATION_CREDENTIALS", "FAL_KEY"):
        assert name not in env
    assert env["HF_HOME"] == "/models"
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(WORKER_ROOT)
    assert launch.command()[0] == sys.executable and launch.command()[-2:] == ["-m", "runtime_worker"]
    assert "-s" in launch.command() and "-P" in launch.command()
    fake = tmp_path / "python"
    monkeypatch.setenv("SCENE_RIPPER_WORKER_PYTHON", str(fake))
    with pytest.raises(WorkerUnavailable):
        default_launch()
    fake.write_text("#!/bin/sh\n")
    assert default_launch().interpreter == fake


def test_managed_packages_only_accompany_the_managed_interpreter(monkeypatch, tmp_path):
    import core.runtime_supervisor as module

    managed = tmp_path / "python" / "bin" / "python3"
    managed.parent.mkdir(parents=True)
    managed.write_text("#!/bin/sh\n")
    packages = tmp_path / "packages"
    packages.mkdir()
    monkeypatch.setattr(module, "managed_interpreter_path", lambda: managed)
    monkeypatch.setattr("core.paths.get_managed_package_search_paths", lambda: [packages])
    monkeypatch.setenv("SCENE_RIPPER_WORKER_PYTHON", sys.executable)
    assert default_launch().package_paths == ()  # developer interpreter: no 3.11 wheels shadowing it
    monkeypatch.setenv("SCENE_RIPPER_WORKER_PYTHON", str(managed))
    assert default_launch().package_paths == (packages,)


def test_frozen_host_never_uses_its_own_executable(monkeypatch):
    monkeypatch.delenv("SCENE_RIPPER_WORKER_PYTHON", raising=False)
    monkeypatch.setattr("core.paths.is_frozen", lambda: True)
    monkeypatch.setattr("core.paths.get_managed_python_dir", lambda: Path("/nonexistent/managed"))
    with pytest.raises(WorkerUnavailable, match="Managed Python"):
        default_launch()


# Transcription integration: the host maps worker results back to segments.

def test_transcription_reads_worker_output_and_maps_failures(monkeypatch, tmp_path):
    from core import transcription

    class FakeSupervisor:
        def run(self, family, kind, args, **options):
            assert family == "transcription" and kind == "transcribe" and args["ffmpeg"]
            out = tmp_path / "transcript.json"
            out.write_text('{"schema_version": 1, "language": "en", "duration": 1.0, "model": "tiny.en", "segments": [{"start": 0.0, "end": 0.5, "text": "hi", "confidence": -0.1, "words": [{"start": 0.0, "end": 0.5, "text": "hi", "probability": 0.9}]}]}')
            options["progress"](1.0, "done")
            return {"result_path": str(out), "segment_count": 1, "language": "en"}

    monkeypatch.setattr("core.runtime_supervisor.default_supervisor", lambda: FakeSupervisor())
    monkeypatch.setattr(transcription, "_require_ffmpeg", lambda: "/usr/bin/ffmpeg")
    seen = []
    segments, language = transcription._transcribe_in_worker(tmp_path / "a.mp4", "tiny.en", "en", lambda f, m: seen.append(m), extract_audio=True)
    assert language == "en" and segments[0].text == "hi" and segments[0].words[0].text == "hi" and seen == ["done"]

    class Crashing:
        def run(self, *args, **kwargs):
            raise WorkerCrashed("boom", 9, "stderr tail")

    monkeypatch.setattr("core.runtime_supervisor.default_supervisor", lambda: Crashing())
    with pytest.raises(transcription.TranscriptionError, match="crashed"):
        transcription._transcribe_in_worker(tmp_path / "a.mp4", "tiny.en", "en", None, extract_audio=False)


def test_native_worker_toggle(monkeypatch):
    from core import transcription

    monkeypatch.setenv("SCENE_RIPPER_NATIVE_WORKERS", "0")
    assert transcription.native_worker_enabled() is False
    monkeypatch.setenv("SCENE_RIPPER_NATIVE_WORKERS", "1")
    assert transcription.native_worker_enabled() is True


def test_worker_staging_is_removed_after_the_transcript_is_read(monkeypatch, tmp_path):
    from core import transcription

    staging = tmp_path / "worker" / "task"
    staging.mkdir(parents=True)
    (staging / "audio.wav").write_bytes(b"pcm")
    out = staging / "transcript.json"
    out.write_text('{"schema_version": 1, "language": "en", "duration": 1.0, "model": "tiny.en", "segments": []}')

    class Sup:
        def run(self, family, kind, args, **options):
            return {"result_path": str(out)}

    monkeypatch.setattr("core.runtime_supervisor.default_supervisor", lambda: Sup())
    segments, _ = transcription._transcribe_in_worker(tmp_path / "a.wav", "tiny.en", "en", None, extract_audio=False)
    assert segments == [] and not staging.exists()


def test_cancel_event_reaches_the_worker_call(monkeypatch, tmp_path):
    from core import transcription

    seen = {}

    class Sup:
        def run(self, family, kind, args, **options):
            seen["cancel"] = options.get("cancel_event")
            raise WorkerCancelled("cancelled")

    monkeypatch.setenv("SCENE_RIPPER_NATIVE_WORKERS", "1")
    monkeypatch.setattr("core.runtime_supervisor.default_supervisor", lambda: Sup())
    monkeypatch.setattr(transcription, "_require_ffmpeg", lambda: "/usr/bin/ffmpeg")
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(WorkerCancelled):
        transcription._transcribe_video_faster_whisper(tmp_path / "v.mp4", "tiny.en", "en", "backend", 12.0, None, cancel_event=cancel)
    assert seen["cancel"] is cancel


def test_native_worker_setting_round_trips_in_the_transcription_section(tmp_path, monkeypatch):
    from core.settings import Settings, _load_from_json, _settings_to_json

    settings = Settings()
    settings.native_worker_isolation = False
    data = _settings_to_json(settings)
    assert data["transcription"]["native_worker_isolation"] is False
    assert "native_worker_isolation" not in data.get("updates", {})
    path = tmp_path / "config.json"
    import json

    path.write_text(json.dumps(data))
    loaded = _load_from_json(path, Settings())
    assert loaded.native_worker_isolation is False


def test_agents_can_read_and_toggle_native_worker_isolation(monkeypatch, tmp_path):
    from core.spine import settings_io

    class Fake:
        native_worker_isolation = True
        transcription_model = "tiny.en"
        transcription_language = "en"

    saved = []
    monkeypatch.setattr("core.settings.load_settings", lambda *a, **k: Fake())
    monkeypatch.setattr("core.settings.save_settings", lambda s: saved.append(s.native_worker_isolation))
    result = settings_io.update_settings("native_worker_isolation", "false")
    assert result["success"] and saved == [False]
    assert not settings_io.update_settings("native_worker_isolation", "maybe")["success"]


def test_worker_dependency_and_model_failures_keep_their_critical_classes(monkeypatch, tmp_path):
    from core import transcription
    from core.transcription_models import FasterWhisperNotInstalledError, ModelDownloadError

    class Sup:
        def __init__(self, kind):
            self.kind = kind

        def run(self, *args, **kwargs):
            raise WorkerTaskError("boom", self.kind)

    monkeypatch.setattr("core.runtime_supervisor.default_supervisor", lambda: Sup("dependency_missing"))
    with pytest.raises(FasterWhisperNotInstalledError):
        transcription._transcribe_in_worker(tmp_path / "a.wav", "tiny.en", "en", None, extract_audio=False)
    monkeypatch.setattr("core.runtime_supervisor.default_supervisor", lambda: Sup("model"))
    with pytest.raises(ModelDownloadError):
        transcription._transcribe_in_worker(tmp_path / "a.wav", "tiny.en", "en", None, extract_audio=False)


def test_worker_reports_import_errors_as_dependency_missing(tmp_path):
    from tests.test_runtime_worker_protocol import _hello, _run_worker

    proc, messages = _run_worker([
        _hello(tmp_path),
        {"type": "task", "id": "t", "kind": "transcribe", "args": {"media_path": str(tmp_path / "x.wav"), "model": "tiny.en"}},
        {"type": "shutdown"},
    ])
    assert messages[1]["type"] == "error" and messages[1]["kind"] in ("task", "dependency_missing", "model")


def test_source_mode_finds_native_runtime_in_linux_managed_site_packages(monkeypatch, tmp_path):
    """Native wheels installed by managed pip must make the worker use that Python."""
    import importlib.util

    from core import paths

    app_support = tmp_path / "support"
    python_dir = app_support / "python"
    managed = python_dir / "bin" / "python3"
    managed.parent.mkdir(parents=True)
    managed.write_text("#!/bin/sh\n")
    site_packages = python_dir / "lib" / "python3.11" / "site-packages"
    (site_packages / "torch").mkdir(parents=True)
    (site_packages / "torch" / "__init__.py").write_text("installed by managed pip\n")
    (app_support / "packages").mkdir()

    monkeypatch.setenv("SCENE_RIPPER_APP_SUPPORT_DIR", str(app_support))
    monkeypatch.delenv("SCENE_RIPPER_WORKER_PYTHON", raising=False)
    monkeypatch.setattr(paths.sys, "platform", "linux")
    monkeypatch.setattr(paths, "is_frozen", lambda: False)
    # The AppImage host cannot import managed-interpreter-only packages itself.
    monkeypatch.setattr(importlib.util, "find_spec", lambda _module: None)

    launch = default_launch("vision")

    assert launch.interpreter == managed
    assert launch.package_paths == (app_support / "packages", site_packages)


def test_source_mode_uses_the_managed_interpreter_when_the_runtime_lives_there(monkeypatch, tmp_path):
    import importlib.machinery

    import core.runtime_supervisor as module

    managed = tmp_path / "python" / "bin" / "python3"
    managed.parent.mkdir(parents=True)
    managed.write_text("#!/bin/sh\n")
    packages = tmp_path / "packages"
    (packages / "faster_whisper").mkdir(parents=True)
    origin = packages / "faster_whisper" / "__init__.py"
    origin.write_text("")
    monkeypatch.setattr(module, "managed_interpreter_path", lambda: managed)
    monkeypatch.setattr("core.paths.get_managed_package_search_paths", lambda: [packages])
    monkeypatch.delenv("SCENE_RIPPER_WORKER_PYTHON", raising=False)
    monkeypatch.setattr("core.paths.is_frozen", lambda: False)
    spec = importlib.machinery.ModuleSpec("faster_whisper", None, origin=str(origin))
    monkeypatch.setattr("importlib.util.find_spec", lambda name: spec if name == "faster_whisper" else None)
    launch = default_launch("transcription")
    assert launch.interpreter == managed and launch.package_paths == (packages,)
    # A runtime installed in the developer environment keeps the developer interpreter.
    monkeypatch.setattr("importlib.util.find_spec", lambda name: importlib.machinery.ModuleSpec(name, None, origin="/opt/venv/site-packages/faster_whisper/__init__.py"))
    launch = default_launch("transcription")
    assert launch.interpreter == Path(sys.executable) and launch.package_paths == ()


# U13 packaged evidence: the host validates an installed runtime through the
# worker, never by importing interpreter-specific wheels into itself.

def test_probe_runs_in_the_worker_and_restart_family_retires_it(supervisor):
    first = supervisor.worker("test")
    assert "probe" in first.capabilities
    with pytest.raises(WorkerTaskError, match="Unknown probe module"):
        supervisor.run("test", "probe", {"module": "os"})  # allowlisted modules only
    try:
        result = supervisor.run("test", "probe", {"module": "faster_whisper"})
    except WorkerTaskError as exc:
        assert "faster_whisper" in str(exc)  # dependency missing in this checkout
    else:
        assert result["ok"] and result["python"] == sys.executable
    supervisor.restart_family("test")
    assert not first.alive
    second = supervisor.worker("test")
    assert second is not first and second.alive and second.pid != first.pid


def test_transcribe_runtime_validation_probes_the_worker_when_isolated(monkeypatch):
    from core import feature_registry, runtime_profiles

    probed = []
    monkeypatch.setenv("SCENE_RIPPER_NATIVE_WORKERS", "1")
    monkeypatch.setattr(runtime_profiles, "probe_profile_runtime", lambda profile, **kw: probed.append((profile, kw.get("restart"))) or {"ok": True})
    monkeypatch.setattr(
        "core.transcription.ensure_faster_whisper_runtime_available",
        lambda: (_ for _ in ()).throw(AssertionError("host must not import faster_whisper")),
    )
    feature_registry._validate_feature_runtime("transcribe")
    assert probed == [("transcription-whisper", False)]  # readiness checks never restart the worker
    monkeypatch.setenv("SCENE_RIPPER_NATIVE_WORKERS", "0")
    called = []
    monkeypatch.setattr("core.transcription.ensure_faster_whisper_runtime_available", lambda: called.append(True))
    feature_registry._validate_feature_runtime("transcribe")
    assert called == [True]


def test_probe_profile_runtime_maps_worker_failures_to_runtime_errors(monkeypatch, tmp_path):
    from core import runtime_profiles, runtime_supervisor

    sup = RuntimeSupervisor(staging_root=tmp_path / "staging")
    sup.launch_factory = lambda family: _launch()
    monkeypatch.setattr(runtime_supervisor, "_default", sup)
    monkeypatch.setattr(runtime_supervisor, "default_supervisor", lambda: sup)
    try:
        broken = runtime_profiles.RuntimeProfile(
            id="broken", family="test", features=(), task_kinds=(), description="", probe_module="not_allowlisted",
        )
        monkeypatch.setitem(runtime_profiles.PROFILES, "broken", broken)
        with pytest.raises(RuntimeError, match="not_allowlisted runtime is incomplete"):
            runtime_profiles.probe_profile_runtime("broken")
        plain = runtime_profiles.RuntimeProfile(id="plain", family="test", features=(), task_kinds=(), description="")
        monkeypatch.setitem(runtime_profiles.PROFILES, "plain", plain)
        assert runtime_profiles.probe_profile_runtime("plain") == {"ok": True, "profile": "plain", "probed": False}
    finally:
        sup.shutdown()


def test_staged_install_refuses_a_runtime_imported_from_outside_the_stage(monkeypatch, app_support):
    from core import runtime_profiles

    monkeypatch.setattr("core.feature_registry.stage_feature_packages", _fake_stage("new.txt"))
    monkeypatch.setattr(
        runtime_profiles, "probe_profile_runtime",
        lambda profile, staged_paths=(): {"ok": True, "file": str(app_support / "packages" / "faster_whisper" / "__init__.py")},
    )
    result = runtime_profiles.install_profile("transcription-whisper")
    assert not result["success"] and "outside the staged directory" in result["error"]
    assert runtime_profiles.profile_overlays("transcription-whisper") == []
    assert not any((app_support / "packages-staging").iterdir())

    monkeypatch.setattr(
        runtime_profiles, "probe_profile_runtime",
        lambda profile, staged_paths=(): {"ok": True, "file": str(staged_paths[0] / "faster_whisper" / "__init__.py")},
    )
    assert runtime_profiles.install_profile("transcription-whisper")["success"]


def test_cancel_after_staging_never_promotes(monkeypatch, app_support):
    from threading import Event

    from core import runtime_profiles

    cancel = Event()
    monkeypatch.setattr("core.feature_registry.stage_feature_packages", _fake_stage("late.txt"))

    def probe_then_cancel(profile, staged_paths=()):
        cancel.set()  # the user cancels while the health check is running
        return {"ok": True, "file": str(staged_paths[0] / "late.txt")}

    monkeypatch.setattr(runtime_profiles, "probe_profile_runtime", probe_then_cancel)
    result = runtime_profiles.install_profile("transcription-whisper", cancel_event=cancel)
    assert result["cancelled"] and not result["success"]
    assert runtime_profiles.profile_overlays("transcription-whisper") == []


def test_rollback_reports_failure_when_the_overlay_cannot_be_moved(monkeypatch, app_support):
    from core import runtime_profiles

    monkeypatch.setattr("core.feature_registry.stage_feature_packages", _fake_stage("v1.txt"))
    monkeypatch.setattr(runtime_profiles, "probe_profile_runtime", lambda profile, staged_paths=(): {"ok": True, "file": str(staged_paths[0] / "v1.txt") if staged_paths else ""})
    overlay = Path(runtime_profiles.install_profile("transcription-whisper")["promoted_dir"])
    monkeypatch.setattr(runtime_profiles.os, "replace", lambda src, dst: (_ for _ in ()).throw(OSError("busy")))
    failed = runtime_profiles.rollback_profile("transcription-whisper")
    assert failed["success"] is False and "Could not remove overlay" in failed["error"]
    assert overlay.is_dir()  # nothing half-deleted


def test_readiness_probe_reuses_the_warm_worker_and_caches(monkeypatch, tmp_path):
    from core import runtime_profiles, runtime_supervisor

    sup = RuntimeSupervisor(staging_root=tmp_path / "staging")
    sup.launch_factory = lambda family: _launch()
    monkeypatch.setattr(runtime_supervisor, "_default", sup)
    monkeypatch.setattr(runtime_supervisor, "default_supervisor", lambda: sup)
    monkeypatch.setattr("core.paths.get_app_support_dir", lambda: tmp_path / "support")
    runtime_profiles._probe_cache.clear()
    plain = runtime_profiles.RuntimeProfile(id="plain", family="test", features=(), task_kinds=(), description="", probe_module="faster_whisper")
    monkeypatch.setitem(runtime_profiles.PROFILES, "plain", plain)
    try:
        first = sup.worker("test")
        runs = []
        real_run = sup.run
        monkeypatch.setattr(sup, "run", lambda *a, **k: runs.append(a) or real_run(*a, **k))
        try:
            runtime_profiles.probe_profile_runtime("plain", restart=False)
        except RuntimeError:
            pass  # faster_whisper may be absent here; the routing is what matters
        else:
            runtime_profiles.probe_profile_runtime("plain", restart=False)
            assert len(runs) == 1  # second readiness check served from the cache
        assert sup.worker("test") is first  # never restarted by a readiness check
    finally:
        sup.shutdown()
        runtime_profiles._probe_cache.clear()


def test_task_timeout_reports_the_worker_stderr_tail(tmp_path, monkeypatch):
    """A timeout must say how far the worker got, not just that it ran out of time.

    The packaged Windows probe sat silent for its whole ceiling twice; the error
    named the timeout and nothing else, so two CI cycles produced no evidence
    about where the import stopped.
    """
    from core.runtime_supervisor import ManagedWorker, WorkerError, WorkerLaunch

    script = tmp_path / "slow_worker.py"
    script.write_text(
        "import sys, json, time\n"
        "sys.stderr.write('probe: importing thing\\n'); sys.stderr.flush()\n"
        "line = sys.stdin.readline()\n"
        "sys.stdout.write(json.dumps({'type': 'ready', 'protocol': "
        "json.loads(line)['protocol'], 'pid': 1, 'python': sys.executable, "
        "'capabilities': ['probe']}) + '\\n'); sys.stdout.flush()\n"
        "sys.stdin.readline()\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    # start() insists the worker package exists under worker_root before spawning.
    (tmp_path / "runtime_worker").mkdir()
    (tmp_path / "runtime_worker" / "__main__.py").write_text("", encoding="utf-8")
    launch = WorkerLaunch(interpreter=Path(sys.executable), worker_root=tmp_path)
    launch_cmd = [str(launch.interpreter), str(script)]
    monkeypatch.setattr(WorkerLaunch, "command", lambda self: launch_cmd)
    worker = ManagedWorker(launch, staging_root=tmp_path / "staging")

    worker.start()
    try:
        with pytest.raises(WorkerError) as excinfo:
            worker.run("probe", {"module": "thing"}, timeout=1.0)
    finally:
        worker.close()

    message = str(excinfo.value)
    assert "timed out" in message
    assert "probe: importing thing" in message, message
