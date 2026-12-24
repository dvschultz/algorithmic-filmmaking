"""Keep every test run out of the real Application Support folder.

Lock records are permanent by design (core/project_lock.py), so each test that
opened a project at a new temporary path left empty files there for good.
"""

import atexit
import os
import shutil
import tempfile

if not os.environ.get("SCENE_RIPPER_APP_SUPPORT_DIR", "").strip():
    _support_dir = tempfile.mkdtemp(prefix="scene-ripper-tests-")
    os.environ["SCENE_RIPPER_APP_SUPPORT_DIR"] = _support_dir
    atexit.register(shutil.rmtree, _support_dir, ignore_errors=True)
