"""The casting example runs, and its part is what it says."""
import importlib.util
from pathlib import Path

import pytest

from voxelcad import _kernels
from voxelcad.mesh_repair import closure_report, n_pieces

EXAMPLE = Path(__file__).parent.parent / 'examples/cast_porous_electrode.py'


@pytest.mark.skipif(not _kernels.CYTHON_AVAILABLE, reason="needs the kernel")
@pytest.mark.filterwarnings("ignore:The triangles are too large")
def test_the_casting_example(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location('example', EXAMPLE)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    monkeypatch.setattr(example, 'VOXEL', 0.15)         # three times as fast
    monkeypatch.setattr(example, 'MAX_MB', 1.5)
    mesh = example.main(str(tmp_path / 'part'))
    said = capsys.readouterr().out
    assert said.count('walls ') >= 2, "the first lattice is too thin"
    assert closure_report(mesh)['watertight'] and n_pieces(mesh) == 1
    assert (tmp_path / 'part.stl').stat().st_size <= 1.5e6
    assert (tmp_path / 'part.3mf').exists()
    assert mesh.bounds[5] - mesh.bounds[4] == pytest.approx(13, abs=0.4)
