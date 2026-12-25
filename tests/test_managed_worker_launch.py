"""Packaged workers can start without an inherited search path and exit on shutdown."""

import subprocess
import sys
from pathlib import Path

import pytest

from core.runtime_supervisor import WorkerLaunch
from core.runtime_worker.protocol import PROTOCOL_VERSION, encode


@pytest.mark.parametrize("ignore_pythonpath", [False, True])
def test_managed_worker_exits_with_host_pipe_open(tmp_path, ignore_pythonpath):
    root = Path(__file__).resolve().parents[1]
    launch = WorkerLaunch(
        Path(sys.executable), root / "core",
        package_paths=(tmp_path,) if ignore_pythonpath else (), engine_root=root,
    )
    env = launch.environment()
    if ignore_pythonpath:
        env.pop("PYTHONPATH")
    with subprocess.Popen(
        launch.command(), env=env, cwd=tmp_path,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as worker:
        try:
            worker.stdin.write(encode({
                "type": "hello", "protocol": PROTOCOL_VERSION, "staging_dir": str(tmp_path),
            }) + encode({"type": "shutdown"}))
            worker.stdin.flush()
            assert worker.wait(timeout=10) == 0, worker.stderr.read()
            assert b'"ready"' in worker.stdout.read()
        finally:
            if worker.poll() is None:
                worker.kill()
