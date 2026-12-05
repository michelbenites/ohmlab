import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_module(*args):
    return subprocess.run([sys.executable, "-m", "ohmlab", *args], cwd=ROOT, capture_output=True, text=True)


def test_module_runs_the_cli():
    done = run_module("--version")
    assert done.returncode == 0
    assert done.stdout.strip() == "ohmlab 0.1.0"


def test_module_returns_exit_code():
    done = run_module("check", "examples/bad/no_ground.cir")
    assert done.returncode == 1
    assert "circuit has no ground" in done.stderr
