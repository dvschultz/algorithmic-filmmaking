"""Test runs must not write to the user's Application Support folder."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.paths import get_app_support_dir
from core.project_lock import acquire_lock_record

ROOT = Path(__file__).resolve().parents[1]


CHANGES_THE_VARIABLE = """
import os

import pytest

from core.paths import get_app_support_dir


def check():
    assert get_app_support_dir().name.startswith("scene-ripper-tests-")


@pytest.fixture(scope="module")
def whole_file():
    yield
    check()


@pytest.fixture
def one_test():
    yield
    check()


@pytest.fixture(scope="class")
def next_class():
    check()


def test_changes_it(whole_file, one_test):
    os.environ["SCENE_RIPPER_APP_SUPPORT_DIR"] = ""


class TestNext:
    def test_has_it_back(self, next_class):
        check()

    def test_changes_it_last(self):
        os.environ["SCENE_RIPPER_APP_SUPPORT_DIR"] = ""
"""


def run_pytest(tmp_path, *arguments, **variables):
    """A new pytest run whose home and temporary folders are under `tmp_path`."""
    for name in ("home/real", "temp"):
        (tmp_path / name).mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "SCENE_RIPPER_APP_"))}
    env.update(dict.fromkeys(("HOME", "USERPROFILE", "LOCALAPPDATA"), str(tmp_path / "home")))
    env.update(dict.fromkeys(("TMPDIR", "TEMP", "TMP"), str(tmp_path / "temp")))
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *arguments]
    run = subprocess.run(command, cwd=ROOT, env={**env, **variables}, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not list((tmp_path / "home").rglob("*.lock"))
    assert not list((tmp_path / "temp").glob("scene-ripper-tests-*"))


def test_a_lock_record_lands_in_the_temporary_folder():
    folder = get_app_support_dir()
    assert folder.name.startswith("scene-ripper-tests-")
    with acquire_lock_record("isolation"):
        assert list(folder.rglob("*.lock"))
    if seen := os.environ.get("ISOLATION_SEEN"):
        with open(seen, "a") as stream:
            stream.write(f"{folder}\n")


def test_a_change_to_the_variable_ends_with_the_test_that_made_it(tmp_path):
    probe = tmp_path / "test_probe.py"
    probe.write_text(CHANGES_THE_VARIABLE)
    run_pytest(tmp_path, "-p", "conftest", str(probe), PYTHONPATH=str(ROOT))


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
    seen = tmp_path / "seen"
    variables = {k: str(tmp_path / "home" / v) if v == "real" else v for k, v in inherited.items() if k != "workers"}
    probe = f"{Path(__file__).relative_to(ROOT).as_posix()}::test_a_lock_record_lands_in_the_temporary_folder"
    run_pytest(tmp_path, probe, *(["-n", workers, "--dist=each"] if workers else []), ISOLATION_SEEN=str(seen), **variables)
    folders = seen.read_text().split("\n")[:-1]
    assert len(set(folders)) == len(folders) == int(workers or 1)
