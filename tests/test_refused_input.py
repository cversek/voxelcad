"""What used to give a wrong part without a word."""
import numpy as np
import pytest

import voxelcad.environment as ENV
from voxelcad import Cube, Cylinder, Sphere, _kernels
from voxelcad.mesh_repair import closure_report
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

pv = pytest.importorskip("pyvista")

KERNELS = ['compute_sdf_cdt', 'convolve_sdf_spatial', 'fused_scale_convolve',
           'sweep_mc_mesh', 'fused_stl_export', 'fused_mesh_export',
           'collapse_edges']


@pytest.fixture(params=['kernel', 'numpy'])
def path(request, monkeypatch):
    if request.param == 'numpy':
        for name in KERNELS:
            monkeypatch.setattr(_kernels, name, None)
        monkeypatch.setattr(ENV, 'use_cython', False)
    elif not _kernels.CYTHON_AVAILABLE:
        pytest.skip("kernels not compiled")
    return request.param


def test_an_array_that_does_not_fit_its_grid_is_refused():
    """The grid of a combined part changes when it is rendered."""
    def part():
        cube = Cube(6, voxel_size=0.2, center=True)
        return cube & cube.translate([2, 0, 0])
    a = part()
    with pytest.raises(ValueError, match=r'does not fit .*render_volume\(\)'):
        VoxelModel(grid=a.grid, voxel_data=(a.render_volume(),
                                            a._unpack_volume())[1])
    b = part()
    b.render_volume()
    same = VoxelModel(grid=b.grid, voxel_data=b._unpack_volume())
    assert same.render_surface_mesh().volume == pytest.approx(4 * 36, rel=0.02)


@pytest.mark.parametrize('dtype', ['uint8', 'int64', 'float32'])
def test_an_array_that_is_not_boolean_is_refused(dtype):
    """uint8 is how packed voxels are kept, so it was read as eight each."""
    grid = VoxelGrid((0, 4), (0, 4), (0, 4), voxel_size=0.5)
    V = np.ones((8, 8, 8), dtype=dtype)
    with pytest.raises(TypeError, match='must be a boolean array'):
        VoxelModel(grid=grid, voxel_data=V)
    assert VoxelModel(grid=grid, voxel_data=V.astype(bool)).voxel_data is not None


@pytest.mark.parametrize('stride', [1, 2])
@pytest.mark.parametrize('method', ['auto', 'cdt'])
def test_cutoff_0_is_no_filter(tmp_path, method, stride):
    if not _kernels.CYTHON_AVAILABLE:
        pytest.skip("kernels not compiled")
    part = Cube(6, voxel_size=0.2, center=True)
    options = dict(method=method, mc_stride=stride, lowpass_cutoff=0)
    mesh = part.render_surface_mesh(cache=False, **options)
    part.export(str(tmp_path / 'part.stl'), **options)
    for made in (mesh, pv.read(tmp_path / 'part.stl')):
        assert closure_report(made)['watertight']
        # An unfiltered cube has cut edges and nothing else amiss
        assert made.volume == pytest.approx(216, rel=0.03 * stride)
    moved = part.render_surface_mesh(cache=False, isovalue=0.5,
                                     mc_stride=stride, lowpass_cutoff=0)
    assert moved.volume == pytest.approx(125, rel=0.05 * stride)


@pytest.mark.parametrize('stride', [1, 2])
@pytest.mark.parametrize('cutoff', [0, 0.25])
def test_a_solid_that_fills_its_grid_is_closed(path, cutoff, stride):
    pytest.importorskip("scipy")
    grid = VoxelGrid((0, 6), (0, 6), (0, 6), voxel_size=0.2)
    full = VoxelModel(grid=grid, voxel_data=np.ones((30, 30, 30), dtype=bool))
    flat = Cube(6, voxel_size=(0.1, 0.2, 0.3), center=True)
    for part in (full, flat):
        mesh = part.render_surface_mesh(method='cdt', mc_stride=stride,
                                        lowpass_cutoff=cutoff, cache=False)
        assert closure_report(mesh)['watertight']
        assert mesh.volume == pytest.approx(216, rel=0.15)
        middle = (3, 3, 3) if part is full else (0, 0, 0)
        assert mesh.center == pytest.approx(middle, abs=0.11 * stride)


@pytest.mark.parametrize('options,error,said', [
    (dict(isovalue=float('nan')), ValueError, 'not nan'),
    (dict(isovalue=float('-inf')), ValueError, 'not -inf'),
    (dict(lowpass_order=-2), ValueError, 'lowpass_order'),
    (dict(lowpass_order=0), ValueError, 'lowpass_order'),
    (dict(lowpass_order=float('nan')), ValueError, 'lowpass_order'),
    (dict(lowpass_cutoff=-0.1), ValueError, 'lowpass_cutoff'),
    (dict(lowpass_cutoff=float('nan')), ValueError, 'lowpass_cutoff'),
    (dict(target_reduction=75), ValueError, 'from 0 to less than 1'),
    (dict(target_reduction=1.0), ValueError, 'from 0 to less than 1'),
    (dict(target_reduction=-0.5), ValueError, 'from 0 to less than 1'),
    (dict(mc_stride=0), ValueError, 'mc_stride'),
    (dict(mc_stride=1.5), ValueError, 'mc_stride'),
    (dict(method='smooth'), ValueError, 'Unknown method'),
    (dict(target_tris=100), TypeError, 'target_tris'),
])
def test_an_option_that_makes_no_sense_is_refused(tmp_path, options, error, said):
    ball = Sphere(r=3, voxel_size=0.3)
    out = tmp_path / 'part.stl'
    with pytest.raises(error, match=said):
        ball.export(str(out), **options)
    assert not out.exists()
    with pytest.raises(error, match=said):
        ball.render_surface_mesh(**options)


@pytest.mark.parametrize('given,threads', [
    ('3', 3), ('2,4', 2), ('', -1), ('0', -1), ('all', -1)])
def test_the_offset_uses_as_many_threads_as_told(monkeypatch, given, threads):
    from voxelcad import offset
    monkeypatch.setenv('OMP_NUM_THREADS', given)
    assert offset._workers() == threads


def test_a_difference_keeps_its_volume_through_an_array():
    part = Cube(6, voxel_size=0.2, center=True) - Cylinder(
        h=10, r=1, center=True, voxel_size=0.2)
    part.render_volume()
    again = VoxelModel(grid=part.grid, voxel_data=part._unpack_volume())
    assert again.render_surface_mesh().volume == pytest.approx(
        216 - 6 * np.pi, rel=0.02)
