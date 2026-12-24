"""A mesh export must not lose a thin wall in silence.

The mesh is sampled every `mc_stride` voxels and then smoothed, so a wall of a
few voxels can vanish.  Export compares the mesh with the filled voxels and
warns; a solid part must stay quiet.
"""
import re
import subprocess
import sys
import warnings

import numpy as np
import pytest

import voxelcad._kernels as kernels
import voxelcad.voxel_model as voxel_model
from voxelcad import Cube, Cylinder, GyroidCube, Sphere
from voxelcad.mesh_check import (ThinWallWarning, field_stats, mesh_volume,
                                 warn_if_lost)
from voxelcad.utils.spectral import compute_butterworth_kernel
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

from .test_export_face_position import FUSED, all_paths
from .test_export_origin import read_binary_stl


@pytest.fixture(autouse=True)
def sampled_first(monkeypatch):
    """The parts here are made for filter_first=False, where more gets lost.

    So that is the default in this file, and tests of the real one pass
    filter_first=True.
    """
    real = voxel_model._filters_first
    monkeypatch.setattr(voxel_model, '_filters_first',
                        lambda first, *args: real(bool(first), *args))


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
    assert "about 4 voxels" in text and "Use mc_stride=1." in text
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
    assert "Use mc_stride" not in text
    assert "keep mc_stride=1 and use voxel_size=0.25 (64 times" in text


def _render(model, **kw):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        mesh = model.render_surface_mesh(**kw)
    return mesh, [w for w in seen if issubclass(w.category, ThinWallWarning)]


@pytest.mark.parametrize("missing", [(), FUSED], ids=['fused', 'three_stage'])
def test_offset_surface_is_not_checked(missing, tmp_path, monkeypatch):
    """isovalue != 0 asks for a smaller or larger part."""
    m = Sphere(r=0.8, voxel_size=0.4)
    m.render_volume()
    _drop(monkeypatch, missing)
    kw = {'method': 'cdt', 'isovalue': 0.2, 'mc_stride': 1}
    mesh, seen = _render(m, **kw)
    assert 0 < mesh.volume < 0.48 * 4 / 3 * np.pi * 0.8**3      # would warn
    assert not seen
    assert not _export(m, tmp_path, **kw)[1]


def test_render_surface_mesh_warns():
    _, seen = _render(_gyroid(), mc_stride=2)
    assert len(seen) == 1
    assert seen[0].filename == __file__


@pytest.mark.parametrize("kw", [{}, {'target_reduction': 0.5}],
                         ids=['plain', 'decimated'])
def test_cached_mesh_warns_again(kw):
    m = _gyroid()
    first = _render(m, mc_stride=2)[1]
    again = _render(m, mc_stride=2, **kw)[1]
    assert [str(w.message) for w in again] == [str(w.message) for w in first]
    assert len(again) == 1


def test_second_export_through_the_cache_warns_again(tmp_path):
    m = _gyroid()
    for _ in range(2):
        _, seen = _export(m, tmp_path, only_largest_component=True)
        assert len(seen) == 1
        assert seen[0].filename == __file__


def test_empty_model_is_quiet():
    m = _model(np.zeros((12, 12, 12), dtype=bool))
    mesh, seen = _render(m, mc_stride=2)
    assert mesh.n_cells == 0 and not seen


# --- Following the advice ---------------------------------------------------

def _advised(message):
    """The options a warning asks for."""
    if "Use mc_stride=1." in message:
        return {'mc_stride': 1}
    size = re.search(r"voxel_size=(.*?) \(64 times", message).group(1)
    numbers = tuple(float(x) for x in size.strip('()').split(','))
    return {'voxel_size': numbers if len(numbers) > 1 else numbers[0]}


@pytest.mark.parametrize("voxel_size,part", [
    (0.3, lambda v: GyroidCube(10.1, lattice_param=0.5, thresh1=-0.5,
                               thresh2=0.5, center=True, voxel_size=v)),
    (0.6, lambda v: GyroidCube(10.1, lattice_param=0.5, thresh1=-0.5,
                               thresh2=0.5, center=True, voxel_size=v)),
    (1.0, lambda v: Cube([20, 20, 1], voxel_size=v)),
    ((1.0, 1.0, 0.1), lambda v: Cube([40, 40, 0.2], voxel_size=v)),
    (1.0, lambda v: Cylinder(h=20, r=0.5, voxel_size=v, center=True)
        .rotate_x(35).rotate_y(20)),
    (1.0, lambda v: Cylinder(h=20, r=0.3, voxel_size=v, center=True)
        .rotate_x(55).rotate_y(10)),
], ids=['gyroid', 'coarse_gyroid', 'plate', 'flat_voxels',
        'rod', 'thin_rod'])
def test_following_the_advice_ends_the_warnings(voxel_size, part, tmp_path):
    model, stride, asked = part(voxel_size), 2, []
    while True:
        seen = _export(model, tmp_path, mc_stride=stride)[1]
        if not seen:
            break
        advice = _advised(str(seen[0].message))
        asked.append(next(iter(advice)))
        stride = advice.get('mc_stride', stride)
        if 'voxel_size' in advice:
            model = part(advice['voxel_size'])
        assert len(asked) <= 2, asked
    assert asked in (['mc_stride'], ['mc_stride', 'voxel_size'])


# --- Where and when it warns ------------------------------------------------

def _message(stats, stride=2, shape=(64, 64, 64), origin=(0, 0, 0),
             voxel=(1.0, 1.0, 1.0), filter_first=False):
    """What warn_if_lost says about these numbers, '' for nothing."""
    lims = [(o, o + n * v) for o, n, v in zip(origin, shape, voxel)]
    grid = VoxelGrid(*lims, voxel_size=voxel)
    assert tuple(grid.res_vector) == tuple(shape)
    full = {'volume': 1000.0, 'filled_voxels': 1000, 'lost_voxels': 0,
            'lost_in_block': 0, 'block': (0, 0, 0), **stats}
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        warn_if_lost(full, grid, stride, filter_first)
    return str(seen[0].message) if seen else ''


@pytest.mark.parametrize("volume,words", [
    (0.0, "is empty"), (40.0, "almost nothing"), (60.0, "less than half"),
    (480.0, "less than half"), (520.0, ""), (1480.0, ""),
    (1520.0, "thicker")])
def test_volume_limits(volume, words):
    message = _message({'volume': volume})
    assert words in message and bool(words) == bool(message)


@pytest.mark.parametrize("stride,limit", [
    (1, 14), (2, 56), (3, 189), (4, 448)])
def test_lost_voxel_limits(stride, limit):
    lost = {'lost_voxels': 900}
    assert not _message({**lost, 'lost_in_block': limit}, stride)
    message = _message({**lost, 'lost_in_block': limit + 1}, stride)
    assert "900 of 1000 filled voxels" in message
    assert f"about {2 * stride} voxels" in message


@pytest.mark.parametrize("stride", [2, 3, 4])
def test_the_width_it_asks_for_comes_out_whole(stride):
    """With every voxel smoothed: walls and rods, at several places and tilts."""
    message = _message({'volume': 0.0}, stride, filter_first=True)
    wall, rod = map(int, re.search(
        r"about (\d+) voxels, and a round rod (\d+),", message).groups())
    rng = np.random.default_rng(stride)
    at = np.stack(np.indices((56, 56, 56)), axis=-1) - 27.5
    for turn in range(8):
        axes = np.eye(3) if turn < 3 else np.linalg.qr(
            rng.normal(size=(3, 3)))[0]
        x, y, z = np.moveaxis((at - rng.uniform(-3, 3, 3)) @ axes, -1, 0)
        for V in ((abs(x) < wall / 2) & (abs(y) < 14) & (abs(z) < 14),
                  (x**2 + y**2 < rod**2 / 4) & (abs(z) < 18)):
            mesh, seen = _render(_model(V), mc_stride=stride,
                                 filter_first=True)
            assert not seen
            # one piece without a hole
            assert mesh.connectivity()['RegionId'].max() == 0
            assert mesh.n_points - 3 * mesh.n_cells // 2 + mesh.n_cells == 2


@pytest.mark.parametrize("kw,place", [
    (dict(block=(1, 2, 3)), "(24, 40, 56)"),
    (dict(block=(1, 2, 3), stride=1), "(12, 20, 28)"),
    (dict(block=(1, 2, 3), origin=(12345, -70, 1e6)),
     "(12369, -30, 1000056)"),
    (dict(block=(1, 2, 3), voxel=(0.5, 2.0, 0.25)), "(12.0, 80, 14.0)"),
    (dict(block=(0, 0, 0), voxel=(0.0625,) * 3, origin=(12345, 0, 0)),
     "(12345.50, 0.50, 0.50)"),
    # a block cut short by the end of the grid: its own middle
    (dict(block=(2, 0, 1), shape=(36, 64, 20)), "(34, 8, 18)"),
    (dict(block=(0, 0, 0), origin=(-8, -8, -8)), "(0, 0, 0)"),
], ids=['plain', 'stride', 'far', 'flat_voxels', 'fine_and_far', 'cut_short',
        'zero'])
def test_place(kw, place):
    block = kw.pop('block')
    message = _message({'lost_in_block': 9999, 'block': block}, **kw)
    assert f"around {place}." in message


def test_place_of_a_real_fin(tmp_path):
    """All axes different: shape, voxel size, origin and position."""
    V = np.zeros((70, 60, 90), dtype=bool)
    V[4:66, 4:56, 4:40] = True
    V[34:46, 19, 40:62] = True          # x 34..46, y 19, z 40..62
    lims = [(1000, 1035), (-500, -440), (20000, 20022.5)]
    m = VoxelModel(grid=VoxelGrid(*lims, voxel_size=(0.5, 1.0, 0.25)),
                   voxel_data=V)
    _, seen = _export(m, tmp_path)
    assert len(seen) == 1
    # block x 32..48, y 16..32, z 48..64
    assert "around (1020.0, -476, 20014.0)." in str(seen[0].message)


def test_flat_voxels(tmp_path):
    """The volume counts the real voxel, not a cube."""
    voxel = (1.0, 0.5, 0.25)
    assert not _export(Cube([24, 12, 6], voxel_size=voxel), tmp_path)[1]
    message = str(_export(Cube([24, 12, 0.5], voxel_size=voxel),
                          tmp_path)[1][0].message)
    assert "filled voxels 144 " in message


def test_advised_size_keeps_the_shape_of_the_voxel():
    message = _message({'volume': 0.0}, stride=1, voxel=(1.0, 1.0, 0.125))
    assert "voxel_size=(0.25, 0.25, 0.0312) (64 times" in message
    message = _message({'volume': 0.0}, stride=1, voxel=(0.5, 0.5, 0.5))
    assert "voxel_size=0.125 (64 times" in message


def test_volume_far_from_the_origin():
    V = np.zeros((30, 30, 30), dtype=bool)
    V[5:25, 5:25, 5:25] = True
    kern = compute_butterworth_kernel(4, 0.25, 3)['int8']
    packed = np.packbits(V.ravel(order='F'))
    far = dict(ox=1e6, oy=-3e6, oz=2e6)
    mesh, near = {}, {}
    kernels.fused_mesh_export(packed, 30, 30, 30, kern, 1., 1., 1.,
                              stats=near)
    kernels.fused_mesh_export(packed, 30, 30, 30, kern, 1., 1., 1.,
                              stats=mesh, **far)
    assert near['volume'] == pytest.approx(8000, rel=0.02)
    # the vertices are float32: a quarter of a voxel out there
    assert mesh['volume'] == pytest.approx(near['volume'], rel=0.03)
    ball = Sphere(r=5, voxel_size=0.4).render_surface_mesh()
    faces = ball.faces.reshape(-1, 4)[:, 1:]
    assert mesh_volume(ball.points.astype(float) + 1e7, faces) == (
        pytest.approx(ball.volume, rel=1e-5))


def test_stl_volume_far_from_the_origin(tmp_path):
    V = np.zeros((30, 30, 30), dtype=bool)
    V[5:25, 5:25, 5:25] = True
    stats = {}
    kernels.fused_stl_export(
        np.packbits(V.ravel(order='F')), 30, 30, 30,
        compute_butterworth_kernel(4, 0.25, 3)['int8'], 1., 1., 1.,
        str(tmp_path / "far.stl"), stats=stats, ox=1e6, oy=-3e6, oz=2e6)
    tri = read_binary_stl(str(tmp_path / "far.stl"))
    assert stats['volume'] == pytest.approx(
        mesh_volume(tri, np.arange(len(tri)).reshape(-1, 3)), rel=1e-7)
    assert stats['volume'] == pytest.approx(8000, rel=0.04)


def test_the_default_order(tmp_path):
    """A lattice that got lost comes out; one of thinner walls still warns."""
    assert not _export(_gyroid(), tmp_path, filter_first=True)[1]
    thin = GyroidCube(10.1, lattice_param=0.5, thresh1=-0.3, thresh2=0.3,
                      center=True, voxel_size=0.3)
    warning, = _export(thin, tmp_path, filter_first=True)[1]
    text = str(warning.message)
    assert "almost nothing" in text and "Use mc_stride=1." in text
    assert "a wall needs about 3 voxels, and a round rod 4," in text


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
    for kw in ({}, {'mc_stride': 1}, {'filter_first': True}):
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


@pytest.mark.parametrize("filter_first", [False, True])
@pytest.mark.parametrize("n", [32, 96])
def test_a_sharp_edge_stays_quiet(n, filter_first, tmp_path):
    assert not _export(_model(_knife(n)), tmp_path,
                       filter_first=filter_first)[1]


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
    assert [plain[c] for c in counts] == [stl[c] for c in counts]


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("end", [0, -1])
def test_wall_held_by_the_outermost_sample(axis, end):
    """Only the first or the last sample of the axis is inside the mesh."""
    V = np.zeros((31, 31, 31), dtype=bool)      # samples at 0, 3 .. 30
    np.moveaxis(V, axis, 0)[slice(28, 31) if end else slice(0, 3)] = True
    stats = {}
    kernels.fused_mesh_export(
        np.packbits(V.ravel(order='F')), 31, 31, 31,
        compute_butterworth_kernel(4, 0.45, 3)['int8'], 1., 1., 1.,
        stride=3, stats=stats)
    assert stats['volume'] > 0
    assert stats['lost_voxels'] == 0


def test_trailing_bits_are_not_counted(tmp_path):
    """A complement can leave the unused bits of the last byte set."""
    V = np.ones((3, 3, 3), dtype=bool)
    packed = np.packbits(V.ravel(order='F'))
    packed[-1] = 0xFF
    stats = {}
    kernels.fused_mesh_export(
        packed, 3, 3, 3, compute_butterworth_kernel(4, 0.25, 3)['int8'],
        1.0, 1.0, 1.0, stats=stats)
    assert stats['filled_voxels'] == 27


_GUARD = """
import ctypes, mmap, sys
import numpy as np
from voxelcad._kernels import fused_mesh_export
from voxelcad.utils.spectral import compute_butterworth_kernel
kern = compute_butterworth_kernel(4, 0.25, 3)['int8']
page = mmap.PAGESIZE
libc = ctypes.CDLL(None, use_errno=True)
tried = 0
for rx in range(57, 73):
    for ry, rz in ((5, 7), (6, 7), (7, 9)):
        V = np.zeros((rx, ry, rz), bool)
        V[::9, -1, -1] = V[rx // 2, ry // 2, rz // 2] = True  # lost voxels
        packed = np.packbits(V.ravel(order='F'))
        pages = len(packed) // page + 1
        area = mmap.mmap(-1, (pages + 1) * page)
        base = ctypes.addressof(ctypes.c_char.from_buffer(area))
        if libc.mprotect(ctypes.c_void_p(base + pages * page),
                         ctypes.c_size_t(page), 0):
            sys.exit(77)
        end = pages * page
        view = np.frombuffer(area, np.uint8, len(packed), end - len(packed))
        view[:] = packed
        stats = {}
        fused_mesh_export(view, rx, ry, rz, kern, 1., 1., 1., stats=stats)
        assert stats['filled_voxels'] == stats['lost_voxels'] == V.sum()
        tried += 1
print('read', tried)
"""


@pytest.mark.skipif(sys.platform == 'win32', reason="needs mprotect")
def test_nothing_is_read_past_the_volume():
    """The packed volume ends where an unreadable page begins."""
    run = subprocess.run([sys.executable, '-c', _GUARD], capture_output=True,
                         text=True)
    if run.returncode == 77:
        pytest.skip("mprotect refused")
    assert run.returncode == 0, run.stderr[-500:]
    assert run.stdout.strip() == 'read 48'
