"""Keep every test run out of the real Application Support folder.

Lock records are permanent by design (core/project_lock.py), so each test that
opened a project at a new temporary path left empty files there for good.
"""

import atexit
import os
import shutil
import tempfile

import pytest

# Every pytest process gets its own, pytest-xdist workers included. A value already
# in the environment may name the real folder, so it is replaced.
_support_dir = tempfile.mkdtemp(prefix="scene-ripper-tests-")
os.environ["SCENE_RIPPER_APP_SUPPORT_DIR"] = _support_dir
atexit.register(shutil.rmtree, _support_dir, ignore_errors=True)


def _use_support_dir():
    os.environ["SCENE_RIPPER_APP_SUPPORT_DIR"] = _support_dir


# Undo what a test did to the variable, before any fixture is torn down or set up.
@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup():
    _use_support_dir()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_teardown():
    _use_support_dir()
