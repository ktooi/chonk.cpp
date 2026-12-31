"""Run the patched registration owner against real read-only Linux mappings."""
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("g++"), reason="Linux C++ test")
def test_shared_experts(tmp_path):
    root = Path(__file__).resolve().parents[1]
    subprocess.run(["git", "apply", "--include=src/chonk/shared-experts.h",
                    "--include=src/chonk/expert-arena.h",
                    root / "patches/chonk-v2.4.patch"], cwd=tmp_path, check=True)
    subprocess.run(["g++", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-Werror", "-I.",
                    root / "tests/shared-experts.cpp", "-o", "check"], cwd=tmp_path, check=True)
    subprocess.run(["./check"], cwd=tmp_path, check=True, timeout=20)
