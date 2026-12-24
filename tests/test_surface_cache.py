"""The cached surface mesh is only for the options it was made with."""
import numpy as np
import pytest

import voxelcad._kernels as kernels
from voxelcad import Cube, GyroidCube
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

from .test_export_origin import read_binary_stl

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

BASE = dict(mc_stride=2, lowpass_cutoff=0.25, lowpass_order=4, isovalue=0.0,
            method='cdt', only_largest_component=False)


def _part():
    """Walls of about one voxel: every option changes them, crumbs included."""
    return GyroidCube(10.1, lattice_param=0.5, thresh1=-0.5, thresh2=0.5,
                      center=True, voxel_size=0.3)


def _same(a, b):
    return (a.n_points == b.n_points and a.n_cells == b.n_cells
            and np.array_equal(a.points, b.points))


@pytest.mark.parametrize("change", [
    {'mc_stride': 1}, {'lowpass_cutoff': 0.45}, {'lowpass_order': 1},
    {'isovalue': -0.3}, {'method': 'fast_smooth'},
    {'only_largest_component': True}], ids=lambda c: next(iter(c)))
def test_other_options_make_another_mesh(change):
    kw = {**BASE, **change}
    m = _part()
    first = m.render_surface_mesh(**BASE)
    second = m.render_surface_mesh(**kw)
    fresh = _part().render_surface_mesh(**kw)
    assert not _same(first, fresh), "the option must change this part"
    assert _same(second, fresh)
    assert _same(m.render_surface_mesh(**BASE), first)      # and back


def test_same_options_return_the_same_mesh():
    m = _part()
    first = m.render_surface_mesh(**BASE)
    assert m.render_surface_mesh(**BASE) is first
    assert m.pv_surf is first
    # 'auto' is 'fast_smooth'
    auto = m.render_surface_mesh(method='auto')
    assert m.render_surface_mesh(method='fast_smooth') is auto


def test_decimation_uses_the_cached_mesh():
    m = Cube(10, voxel_size=0.5)
    full = m.render_surface_mesh()
    small = m.render_surface_mesh(target_reduction=0.5)
    assert small.n_cells < full.n_cells
    assert m.render_surface_mesh() is full


def test_new_voxels_make_a_new_mesh():
    m = Cube(10, voxel_size=0.5)
    first = m.render_surface_mesh()
    V = m._unpack_volume().copy()
    V[:V.shape[0] // 2] = False
    m.voxel_data = np.packbits(V.ravel(order='F'))
    assert m.render_surface_mesh().volume < 0.6 * first.volume


def test_another_grid_makes_a_new_mesh():
    """The same voxels in another place, or of another size."""
    m = Cube(10, voxel_size=0.5)
    first = m.render_surface_mesh()
    lims = [(100, 100 + n) for n in m.grid.res_vector]
    m.grid = VoxelGrid(*lims, voxel_size=1.0)
    moved = m.render_surface_mesh()
    assert moved.bounds[0] > 99
    assert moved.volume == pytest.approx(8 * first.volume, rel=1e-3)


def test_supplied_mesh_is_returned():
    """A model made around a mesh has no voxels to make another one from."""
    mesh = Cube(4, voxel_size=0.5).render_surface_mesh()
    assert VoxelModel(pv_surf=mesh).render_surface_mesh(mc_stride=3) is mesh


@pytest.mark.parametrize("missing", [(), ('fused_stl_export',)],
                         ids=['largest', 'no_fused_stl'])
def test_export_twice_with_other_stride(missing, tmp_path, monkeypatch):
    for name in missing:
        monkeypatch.setattr(kernels, name, None)
    kw = {} if missing else {'only_largest_component': True}
    files = [str(tmp_path / f"{i}.stl") for i in range(3)]
    m = _part()
    m.export(files[0], mc_stride=2, **kw)
    m.export(files[1], mc_stride=1, **kw)
    _part().export(files[2], mc_stride=1, **kw)
    coarse, fine, fresh = map(read_binary_stl, files)
    assert len(coarse) < len(fine)
    assert np.array_equal(fine, fresh)
