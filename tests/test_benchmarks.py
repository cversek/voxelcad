"""The benchmarks run, and give something that can be right."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

import voxelcad._kernels as kernels

SCRIPT = Path(__file__).resolve().parents[1] / 'benchmarks/run_benchmarks.py'


@pytest.mark.skipif(not kernels.CYTHON_AVAILABLE, reason="needs the kernel")
@pytest.mark.skipif(not SCRIPT.exists(), reason="not a checkout")
def test_all_benchmarks_pass(tmp_path):
    """Run from another folder, and without a package that is not public."""
    paths = os.pathsep.join(path for path in sys.path if path)
    run = subprocess.run(
        [sys.executable, SCRIPT, '--iterations', '1',
         '--output', tmp_path / 'out.json'],
        cwd=tmp_path, env=dict(os.environ, PYTHONPATH=paths),
        capture_output=True, text=True)
    assert run.returncode == 0, run.stdout + run.stderr
    assert 'Results: 14/14 passed' in run.stdout
    assert (tmp_path / 'out.json').stat().st_size > 1000
