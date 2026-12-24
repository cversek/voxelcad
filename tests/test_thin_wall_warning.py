"""A mesh export must not lose a thin wall in silence.

The mesh is sampled every `mc_stride` voxels and then smoothed, so a wall of a
few voxels can vanish.  Export compares the mesh with the filled voxels and
warns; a solid part must stay quiet.
"""
import re
import warnings

import numpy as np
import pytest

import voxelcad._kernels as kernels
from voxelcad import Cube, Cylinder, GyroidCube, Sphere
from voxelcad.mesh_check import ThinWallWarning, field_stats, mesh_volume
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

from .test_export_face_position import PATHS, all_paths
from .test_export_origin import read_binary_stl


def _gyroid():
    return GyroidCube(10.1, lattice_param=0.5, thresh1=-0.5, thresh2=0.5,
                      center=True, voxel_size=0.3)


def _model(V, voxel_size=1.0):
    n = np.array(V.shape) * voxel_size
    grid = VoxelGrid((0, n[0]), (0, n[1]), (0, n[2]), voxel_size=voxel_size)
    return VoxelModel(grid=grid, voxel_data=V)


def _plate(t, offset=0, n=48):
    """A plate of t voxels, 32 x 32, its lower face at layer 20 + offset."""
    V = np.zeros((n, n, n), dtype=bool)
    V[8:40, 8:40, 20 + offset:20 + offset + t] = True
    return V


def _export(model, tmp_path, **kw):
    fname = str(tmp_path / "part.stl")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model.export(fname, **kw)
    return fname, [w for w in seen if issubclass(w.category, ThinWallWarning)]


def _drop(monkeypatch, missing):
    for name in missing:
        monkeypatch.setattr(kernels, name, None)


def test_vanished_gyroid_warns_by_default(tmp_path):
    _, seen = _export(_gyroid(), tmp_path)
    assert len(seen) == 1
    text = str(seen[0].message)
    assert "almost nothing" in text
    assert "mc_stride=1" in text and "voxel_size" in text
    assert "332.5" in text and "0.9" in text    # filled and mesh volume
    assert seen[0].filename == __file__         # points at the caller


@all_paths
def test_every_mesh_path_warns(kw, missing, tmp_path, monkeypatch):
    m = _gyroid()
    m.render_volume()
    _drop(monkeypatch, missing)
    _, seen = _export(m, tmp_path, mc_stride=2, **kw)
    assert len(seen) == 1


@all_paths
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_every_mesh_path_is_quiet_on_a_solid(kw, missing, stride, tmp_path,
                                             monkeypatch):
    m = Cube(size=10, voxel_size=0.4, center=True)
    m.render_volume()
    _drop(monkeypatch, missing)
    assert not _export(m, tmp_path, mc_stride=stride, **kw)[1]


def test_empty_mesh_says_so(tmp_path):
    _, seen = _export(_model(_plate(1, offset=1)), tmp_path)
    assert len(seen) == 1
    assert "empty" in str(seen[0].message)


def test_thin_wall_on_a_big_solid_warns(tmp_path):
    """The total volume hardly changes; the local count sees the fin."""
    V = np.zeros((80, 80, 80), dtype=bool)
    V[8:72, 8:72, 8:48] = True
    V[10:70, 41, 48:72] = True          # a fin one voxel thick, off-sample
    m = _model(V)
    fname, seen = _export(m, tmp_path)
    lost = 60 * 24 / V.sum()
    assert lost < 0.01
    assert len(seen) == 1
    text = str(seen[0].message)
    assert "no mesh near" in text
    x, y, z = map(float, re.search(
        r"around \((.*?), (.*?), (.*?)\)", text).groups())
    assert 10 <= x <= 70 and abs(y - 41) <= 8 and 48 <= z <= 72
    assert not _export(m, tmp_path, mc_stride=1, lowpass_cutoff=0.45)[1]


def test_wall_drawn_too_thick_warns(tmp_path):
    _, seen = _export(_model(_plate(1)), tmp_path, lowpass_cutoff=0.45)
    assert len(seen) == 1
    assert "thicker" in str(seen[0].message)


def test_advice_at_stride_one(tmp_path):
    """mc_stride=1 is no cure when it is already set."""
    V = np.zeros((40, 40, 40), dtype=bool)
    V[20, 20, 4:36] = True
    _, seen = _export(_model(V), tmp_path, mc_stride=1)
    assert len(seen) == 1
    text = str(seen[0].message)
    assert "mc_stride=1" not in text and "voxel_size" in text


def test_offset_surface_is_not_checked(tmp_path):
    """isovalue != 0 asks for a smaller or larger part."""
    m = Sphere(r=5, voxel_size=0.4)
    assert not _export(m, tmp_path, method='cdt', isovalue=4.0)[1]


def test_render_surface_mesh_warns():
    with pytest.warns(ThinWallWarning):
        _gyroid().render_surface_mesh(mc_stride=2)


def test_can_be_silenced(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ThinWallWarning)
        _gyroid().export(str(tmp_path / "part.stl"))


VS = 0.25
ORDINARY = {
    'cube_8': lambda: Cube(size=8 * VS, voxel_size=VS),
    'cube_9_tilted': lambda: Cube(
        size=9 * VS, voxel_size=VS, center=True).rotate_x(30).rotate_z(20),
    'cube_40': lambda: Cube(size=40 * VS, voxel_size=VS),
    'sphere_8': lambda: Sphere(r=4 * VS, voxel_size=VS),
    'sphere_50': lambda: Sphere(r=25 * VS, voxel_size=VS),
    'cylinder_10': lambda: Cylinder(h=10 * VS, r=5 * VS, voxel_size=VS),
    'cone': lambda: Cylinder(h=24 * VS, r1=12 * VS, r2=0.0, voxel_size=VS),
    'plate_4': lambda: Cube(size=[40 * VS, 30 * VS, 4 * VS], voxel_size=VS),
    'rod_5': lambda: Cylinder(h=60 * VS, r=2.5 * VS, voxel_size=VS),
    'tube': lambda: (
        Cylinder(h=30 * VS, r=15 * VS, center=True, voxel_size=VS)
        - Cylinder(h=40 * VS, r=10 * VS, center=True, voxel_size=VS)),
    'bracket': lambda: (
        Cube(size=[40 * VS, 20 * VS, 6 * VS], voxel_size=VS)
        | Cube(size=[6 * VS, 20 * VS, 40 * VS], voxel_size=VS)),
    'drilled_block': lambda: (
        Cube(size=30 * VS, center=True, voxel_size=VS)
        - Cylinder(h=40 * VS, r=6 * VS, center=True, voxel_size=VS)),
    'solid_gyroid': lambda: GyroidCube(
        size=48 * VS, lattice_param=0.125, thresh1=-10.0, thresh2=0.0,
        voxel_size=VS),
    'tilted_block': lambda: Cube(
        size=[50 * VS, 30 * VS, 12 * VS], center=True,
        voxel_size=VS).rotate_x(33).rotate_y(21),
}


@pytest.mark.parametrize("name", sorted(ORDINARY))
def test_ordinary_solids_stay_quiet(name, tmp_path):
    for kw in ({}, {'mc_stride': 1}):
        _, seen = _export(ORDINARY[name](), tmp_path, **kw)
        assert not seen, [str(w.message) for w in seen]


def _knife(n):
    """A wedge of 20 degrees: its edge is thinner than a voxel."""
    x, y, z = np.indices((n, n, n)) + 0.5
    c = n / 2
    return ((abs(z - c) < (x - 4) * np.tan(np.radians(10)))
            & (x < n - 4) & (abs(y - c) < c - 4))


def test_whole_lattice_with_feather_edges_stays_quiet(tmp_path):
    """Walls cut by the faces of the box end in slivers, all over the box."""
    m = GyroidCube(10.1, lattice_param=0.5, thresh1=-0.5, thresh2=0.5,
                   center=True, voxel_size=0.1)
    assert not _export(m, tmp_path)[1]


@pytest.mark.parametrize("n", [32, 96])
def test_a_sharp_edge_stays_quiet(n, tmp_path):
    assert not _export(_model(_knife(n)), tmp_path)[1]


# --- The kernels' numbers against a slow and plain count -------------------

def _slow_lost(V, inside, stride):
    """Filled voxels whose cell, widened by one sample, holds no inside.

    Returns their number, and the most of them in a block of 8^3 cells.
    """
    lost, blocks = 0, {}
    for x, y, z in np.argwhere(V):
        lo = np.array([x, y, z]) // stride      # padded index of sample p - 1
        box = inside[lo[0]:lo[0] + 4, lo[1]:lo[1] + 4, lo[2]:lo[2] + 4]
        if not box.any():
            lost += 1
            at = (x // (8 * stride), y // (8 * stride), z // (8 * stride))
            blocks[at] = blocks.get(at, 0) + 1
    return lost, blocks


@pytest.mark.parametrize("stride", [1, 2, 3, 4, 10])
@pytest.mark.parametrize("seed", [0, 1])
def test_kernel_counts(stride, seed, tmp_path):
    from voxelcad.utils.spectral import compute_butterworth_kernel
    rng = np.random.default_rng(seed)
    V = np.zeros((37, 30, 41), dtype=bool)      # odd sizes: bits not on bytes
    V[2:9, 3:14, 5:20] = True
    V[20:34, 12, 4:37] = True
    V |= rng.random(V.shape) < 0.01
    V[-1, -1, -1] = True                        # the very last bit
    packed = np.packbits(V.ravel(order='F'))
    kern = compute_butterworth_kernel(4, 0.45, 3)['int8']
    field = np.asarray(kernels.fused_scale_convolve(
        packed, *V.shape, kern, stride=stride))
    # The fused kernels fill samples whose probe finds no surface; take the
    # reference from where a fused mesh really is.
    stl, mesh = {}, {}
    fname = str(tmp_path / "k.stl")
    kernels.fused_stl_export(packed, *V.shape, kern, 0.5, 0.6, 0.7, fname,
                             stride=stride, stats=stl, ox=100., oy=-50.)
    v, f = kernels.fused_mesh_export(packed, *V.shape, kern, 0.5, 0.6, 0.7,
                                     stride=stride, stats=mesh, ox=100.)
    for s in (stl, mesh):
        assert s['filled_voxels'] == V.sum()
        assert s['volume'] == pytest.approx(mesh_volume(v, f), rel=1e-3,
                                            abs=1e-3)
    counts = ('filled_voxels', 'lost_voxels', 'lost_in_block', 'block')
    assert [stl[c] for c in counts] == [mesh[c] for c in counts]
    tri = read_binary_stl(fname).reshape(-1, 3)
    assert stl['volume'] == pytest.approx(
        mesh_volume(tri, np.arange(len(tri)).reshape(-1, 3)), rel=1e-3,
        abs=1e-3)
    inside = field > 0
    lost, blocks = _slow_lost(V, inside, stride)
    assert stl['lost_voxels'] == lost
    assert stl['lost_in_block'] == max(blocks.values(), default=0)
    assert blocks.get(stl['block'], 0) == stl['lost_in_block']
    plain = field_stats(V, field, stride)
    assert plain == {c: stl[c] for c in counts}


def test_trailing_bits_are_not_counted(tmp_path):
    """A complement can leave the unused bits of the last byte set."""
    V = np.ones((3, 3, 3), dtype=bool)
    packed = np.packbits(V.ravel(order='F'))
    packed[-1] = 0xFF
    from voxelcad.utils.spectral import compute_butterworth_kernel
    stats = {}
    kernels.fused_mesh_export(
        packed, 3, 3, 3, compute_butterworth_kernel(4, 0.25, 3)['int8'],
        1.0, 1.0, 1.0, stats=stats)
    assert stats['filled_voxels'] == 27
