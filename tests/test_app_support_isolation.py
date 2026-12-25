"""Test runs must not write to the user's Application Support folder."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from core.paths import get_app_support_dir

ROOT = Path(__file__).resolve().parents[1]


def test_support_dir_is_temporary():
    assert Path(tempfile.gettempdir()).resolve() in get_app_support_dir().resolve().parents


def test_an_inherited_override_is_replaced(tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    env["SCENE_RIPPER_APP_SUPPORT_DIR"] = str(tmp_path / "real")
    code = "import conftest, os; print(os.environ['SCENE_RIPPER_APP_SUPPORT_DIR'])"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True, check=True)
    assert "scene-ripper-tests-" in out.stdout
