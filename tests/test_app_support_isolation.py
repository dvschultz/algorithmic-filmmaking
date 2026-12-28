"""Test runs must not write to the user's Application Support folder."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.paths import get_app_support_dir
from core.project_lock import acquire_lock_record

ROOT = Path(__file__).resolve().parents[1]


def test_a_lock_record_lands_in_the_temporary_folder():
    folder = get_app_support_dir()
    with acquire_lock_record("isolation"):
        assert list(folder.rglob("*.lock"))
    assert folder.name.startswith("scene-ripper-tests-")
    if seen := os.environ.get("ISOLATION_SEEN"):
        with open(seen, "a") as stream:
            stream.write(f"{folder}\n")


def test_one_test_changes_the_variable():
    os.environ["SCENE_RIPPER_APP_SUPPORT_DIR"] = ""


def test_the_next_test_has_it_back():
    assert get_app_support_dir().name.startswith("scene-ripper-tests-")


@pytest.mark.parametrize("inherited", [
    {"SCENE_RIPPER_APP_SUPPORT_DIR": "real"},
    {"PYTEST_XDIST_WORKER": "gw0"},
    {"PYTEST_XDIST_WORKER": "gw0", "SCENE_RIPPER_APP_SUPPORT_DIR": "real"},
    {"workers": "2"},
], ids=["override", "worker", "worker and override", "xdist"])
def test_a_new_run_makes_its_own_folder_and_removes_it(tmp_path, inherited):
    workers = inherited.get("workers")
    if workers:
        pytest.importorskip("xdist")
    home = tmp_path / "home"
    real = home / "real"
    real.mkdir(parents=True)
    seen = tmp_path / "seen"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "SCENE_RIPPER_APP_"))}
    env.update(HOME=str(home), LOCALAPPDATA=str(home), ISOLATION_SEEN=str(seen))
    env.update({k: str(real) if v == "real" else v for k, v in inherited.items() if k != "workers"})
    probe = f"{Path(__file__).relative_to(ROOT).as_posix()}::test_a_lock_record_lands_in_the_temporary_folder"
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", probe, *(["-n", workers] if workers else [])]
    run = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    folder = Path(seen.read_text().strip())
    assert folder.name.startswith("scene-ripper-tests-")
    assert not folder.exists()
    assert not list(home.rglob("*.lock"))
