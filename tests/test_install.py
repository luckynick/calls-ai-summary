"""The install line of the README, checked as it is written.

    pytest tests/test_install.py           the line names a Python
    pytest -m e2e tests/test_install.py    the line installs: a fresh environment, needs the network

Speech libraries are built for a new Python months after it comes out. An install line that
leaves the Python to the machine then fails wherever the newest one is the default, so the line
names its own.
"""
import os
import re
import shlex
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ADDRESS = "git+https://github.com/luckynick/calls-ai-summary.git"


def install_line():
    lines = [line.strip() for line in (ROOT / "README.md").read_text(encoding="utf-8").splitlines()]
    found = [line for line in lines
             if line.startswith("uv tool install ") and line.endswith(ADDRESS)]
    assert len(found) == 1, f"the README must hold exactly one install line, it holds {found}"
    return found[0]


def test_the_install_line_names_its_python():
    assert re.search(r" --python 3\.\d+ ", install_line())


@pytest.mark.e2e
def test_the_install_line_installs_a_program_that_starts(tmp_path):
    words = shlex.split(install_line().replace(ADDRESS, ROOT.as_posix()))
    env = {**os.environ,
           "UV_TOOL_DIR": str(tmp_path / "tools"), "UV_TOOL_BIN_DIR": str(tmp_path / "bin")}
    done = subprocess.run(words, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    program = tmp_path / "bin" / ("callnotes.exe" if os.name == "nt" else "callnotes")
    shown = subprocess.run([str(program), "--help"], capture_output=True, text=True)
    assert shown.returncode == 0, shown.stderr[-2000:]
    assert "transcript" in shown.stdout
