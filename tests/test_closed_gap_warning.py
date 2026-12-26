"""A mesh export must not close a slot, a hole or a channel in silence.

Two things happen to a gap that is narrow for the sampling: it fills up, or it
loses its ends and stays behind as a hollow without a way out.  A cavity made
on purpose looks the same in the mesh, so the voxels decide.
"""
import re
import warnings

import numpy as np
import pytest

import voxelcad
import voxelcad._kernels as kernels
from voxelcad import (ClosedGapWarning, Cube, Cylinder, GyroidCube, Sphere,
                      ThinWallWarning)
from voxelcad.mesh_check import (_empty_regions, field_stats, lost_allowed,
                                 sealed_allowed, sealed_stats, warn_if_closed)
from voxelcad.utils.spectral import compute_butterworth_kernel
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

from .test_export_face_position import FUSED, all_paths

pytestmark = pytest.mark.usefixtures('sampled_first')


VS = 0.25
KERNEL = compute_butterworth_kernel(4, 0.25, 3)
AS_IT_IS = np.ones((1, 1, 1), dtype=np.int8)


def _cube(size, **kw):
    return Cube(size, voxel_size=kw.pop('voxel_size', VS), **kw)


def _gyroid(voxel_size=VS):
    return GyroidCube(10, lattice_param=1, thresh1=-1, thresh2=1,
                      voxel_size=voxel_size)


def _slot(width, voxel_size=VS):
    """A block with a slot, open at both ends and on top."""
    return (_cube(8, voxel_size=voxel_size)
            - _cube([width, 10, 6], voxel_size=voxel_size)
            .translate([4, -1, 3]))


def _drilled(r, voxel_size=VS):
    """A block with nine holes right through."""
    m = _cube(8, voxel_size=voxel_size)
    for x in (2, 4, 6):
        for y in (2, 4, 6):
            m = m - Cylinder(r=r, h=12, voxel_size=voxel_size).translate(
                [x, y, -2])
    return m


def _model(V, voxel_size=1.0):
    n = np.array(V.shape) * voxel_size
    grid = VoxelGrid((0, n[0]), (0, n[1]), (0, n[2]), voxel_size=voxel_size)
    return VoxelModel(grid=grid, voxel_data=V)


def _seen(call, *args, **kw):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        call(*args, **kw)
    return seen


def _closed(model, tmp_path, **kw):
    """The texts of the ClosedGapWarnings of an export."""
    seen = _seen(model.export, str(tmp_path / "part.stl"), **kw)
    return [str(w.message) for w in seen
            if issubclass(w.category, ClosedGapWarning)]


# --- Channels that are sealed -----------------------------------------------

@pytest.mark.parametrize("part,kw,hollows,volume", [
    (_gyroid, dict(mc_stride=1), 1458, 163.8),
    (_gyroid, dict(filter_first=True), 1277, 20.95),
    (lambda: _slot(0.5), {}, 1, 4.087),
    (lambda: _slot(0.75), {}, 1, 4.087),
    (lambda: _slot(0.25), dict(mc_stride=1), 1, 3.386),
    (lambda: _drilled(0.4), {}, 9, 5.393),
], ids=['gyroid', 'gyroid_filter_first', 'slot_2', 'slot_3', 'slot_1',
        'drilled'])
def test_sealed_channels_warn(part, kw, hollows, volume, tmp_path):
    texts = _closed(part(), tmp_path, **kw)
    assert len(texts) == 1
    assert "sealed" in texts[0] and "filled up" not in texts[0]
    assert re.search(rf"\b{hollows} hollows? \(", texts[0])
    found = float(re.search(r"\((\S+) cubic units", texts[0]).group(1))
    assert found == pytest.approx(volume, rel=2e-3)


def test_the_numbers_are_those_of_the_mesh():
    """Hollows and volume against the closed shells of the mesh itself."""
    mesh = _seen_mesh(_drilled(0.4)).connectivity()
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    a, b, c = (mesh.points[faces[:, i]].astype(float) for i in range(3))
    volume = np.bincount(mesh.cell_data['RegionId'],
                         np.einsum('ij,ij->i', a, np.cross(b, c)) / 6)
    assert (volume < 0).sum() == 9
    assert -volume[volume < 0].sum() == pytest.approx(5.393, rel=1e-3)


def test_the_default_order(tmp_path):
    """What was sealed stays open; one voxel is still too narrow."""
    for part in (_slot(0.5), _slot(0.75), _drilled(0.5)):
        assert not _closed(part, tmp_path, filter_first=True)
    text, = _closed(_slot(0.25), tmp_path, filter_first=True)
    assert "filled up" in text and "Use mc_stride=1." in text


def _seen_mesh(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.render_surface_mesh(mc_stride=2)


@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("filter_first", [False, True])
@pytest.mark.parametrize("cavity", [
    lambda: Sphere(r=3, voxel_size=VS),
    lambda: _cube([4, 5, 6], center=True).rotate_x(20).rotate_z(30),
], ids=['ball', 'turned_box'])
def test_a_cavity_made_on_purpose_is_quiet(cavity, stride, filter_first,
                                           tmp_path):
    m = _cube(12, center=True) - cavity()
    assert not _closed(m, tmp_path, mc_stride=stride,
                       filter_first=filter_first)


def test_a_cavity_beside_a_sealed_channel_is_not_counted(tmp_path):
    m = _slot(0.5) - Sphere(r=1.25, voxel_size=VS).translate([1.75, 4, 4])
    text, = _closed(m, tmp_path)
    assert "1 hollow (4.0" in text                      # the ball has 8.2


def test_open_means_open_by_a_corner():
    """A row of empty voxels along the diagonal, to the outside."""
    V = np.ones((9, 9, 9), dtype=bool)
    for i in range(5):
        V[i, i, i] = False
    rows = np.array([[5, 5, 5, 5, 0]])
    found = sealed_stats(rows, np.array([40.0]), V.shape, 1,
                         lambda p: _empty_regions(V, p))
    assert found == {'sealed_hollows': 1, 'sealed_cells': 40.0,
                     'sealed_at': (4, 4, 4)}
    V[0, 0, 0] = True                       # now it is a cavity
    found = sealed_stats(rows, np.array([40.0]), V.shape, 1,
                         lambda p: _empty_regions(V, p))
    assert found['sealed_hollows'] == 0


# --- Gaps that fill up ------------------------------------------------------

@pytest.mark.parametrize("part,kw,voxels,blocks", [
    (lambda: _slot(0.25), {}, 442, 4.0),
    (lambda: _slot(0.25), dict(filter_first=True), 438, 4.0),
    (lambda: _drilled(0.25), {}, 936, 4.57),
    (_gyroid, {}, 11762, 32.0),
], ids=['slot', 'slot_filter_first', 'drilled', 'gyroid'])
def test_filled_gaps_warn(part, kw, voxels, blocks, tmp_path):
    m = part()
    text, = _closed(m, tmp_path, **kw)
    assert "filled up" in text and "sealed" not in text
    assert f"{voxels} empty voxels (" in text
    field = kernels.fused_scale_convolve(
        m.voxel_data, *m.grid.res_vector,
        KERNEL['int8_fine' if kw else 'int8'], stride=2, filter_first=bool(kw))
    stats = field_stats(m._unpack_volume(), field, 2)
    assert stats['closed_in_block'] / lost_allowed(2) == pytest.approx(
        blocks, abs=0.01)


def test_place_of_a_filled_slot(tmp_path):
    """All axes different: shape, voxel size, origin and position."""
    V = np.zeros((70, 60, 90), dtype=bool)
    V[4:66, 4:56, 4:86] = True
    V[34:46, 19, 40:62] = False         # x 34..46, y 19, z 40..62: closed in
    V[:35, 19, 48] = False              # ... but for one thin hole
    lims = [(1000, 1035), (-500, -440), (20000, 20022.5)]
    m = VoxelModel(grid=VoxelGrid(*lims, voxel_size=(0.5, 1.0, 0.25)),
                   voxel_data=V)
    text, = _closed(m, tmp_path)
    # block x 32..48, y 16..32, z 48..64
    assert "around (1020.0, -476, 20014.0)." in text


def test_place_and_volume_of_a_sealed_slot(tmp_path):
    V = np.zeros((70, 60, 90), dtype=bool)
    V[4:66, 4:56, 4:86] = True
    V[34:36, :, 40:62] = False
    lims = [(1000, 1035), (-500, -440), (20000, 20022.5)]
    m = VoxelModel(grid=VoxelGrid(*lims, voxel_size=(0.5, 1.0, 0.25)),
                   voxel_data=V)
    text, = _closed(m, tmp_path)
    x, y, z = map(float, re.search(
        r"around \((.*?), (.*?), (.*?)\)", text).groups())
    assert 1017 <= x <= 1018 and -496 <= y <= -444
    assert 20010 <= z <= 20015.5
    volume = float(re.search(r"\((\S+) cubic units", text).group(1))
    assert volume < 2 * 52 * 22 * 0.125


@pytest.mark.parametrize("stride,cells,said", [
    (1, 31.9, False), (1, 32.1, True), (2, 0.99, False), (2, 1.01, True),
    (3, 0.99, False), (3, 1.08, True)])
def test_sealed_limit(stride, cells, said):
    rows = np.array([[1, 1, 1, 1, 0], [3, 1, 1, 1, 1], [5, 1, 1, 1, 2]])
    # The last one is a cavity: it does not help the others over the limit
    volume = np.array([cells / 2, cells / 2, 100.0])
    found = sealed_stats(rows, volume, (99,) * 3, stride,
                         lambda p: np.where(p[:, 0] == 4 * stride, 5, 0))
    assert (found['sealed_hollows'] == 2) == said
    assert (found['sealed_cells'] > 0) == said
    assert sealed_allowed(stride) == (32 if stride == 1 else 1)


@pytest.mark.parametrize("stride,limit", [
    (1, 14), (2, 56), (3, 189), (4, 448)])
def test_filled_limit(stride, limit):
    grid = VoxelGrid((0, 64), (0, 64), (0, 64), voxel_size=1.0)
    stats = {'sealed_hollows': 0, 'closed_voxels': 900,
             'closed_block': (0, 0, 0)}
    assert not _seen(warn_if_closed, {**stats, 'closed_in_block': limit},
                     grid, stride)
    assert len(_seen(warn_if_closed, {**stats, 'closed_in_block': limit + 1},
                     grid, stride)) == 1


# --- Every way to a mesh, and when it speaks --------------------------------

@all_paths
@pytest.mark.parametrize("width", [0.25, 0.5], ids=['filled', 'sealed'])
def test_every_mesh_path_warns(kw, missing, width, tmp_path, monkeypatch):
    m = _slot(width)
    m.render_volume()
    for name in missing + (('connected_labels',) if missing else ()):
        monkeypatch.setattr(kernels, name, None)
    if kw.get('method') == 'cdt' and width == 0.5:
        pytest.skip("its distance field leaves this slot open")
    assert len(_closed(m, tmp_path, mc_stride=2, **kw)) == 1


@all_paths
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_every_mesh_path_is_quiet_on_a_solid(kw, missing, stride, tmp_path,
                                             monkeypatch):
    m = _cube(10, center=True)
    m.render_volume()
    for name in missing:
        monkeypatch.setattr(kernels, name, None)
    assert not _closed(m, tmp_path, mc_stride=stride, **kw)


def test_the_two_warnings_are_filtered_apart(tmp_path):
    """One class for missing solid, one for closed gaps."""
    assert not issubclass(ClosedGapWarning, ThinWallWarning)
    assert not issubclass(ThinWallWarning, ClosedGapWarning)
    assert voxelcad.ClosedGapWarning is ClosedGapWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", ClosedGapWarning)
        _slot(0.5).export(str(tmp_path / "part.stl"))


def test_points_at_the_caller_and_comes_again_from_the_cache():
    m = _slot(0.5)
    first = _seen(m.render_surface_mesh, mc_stride=2)
    again = _seen(m.render_surface_mesh, mc_stride=2)
    assert [str(w.message) for w in first] == [str(w.message) for w in again]
    assert [w.category for w in again] == [ClosedGapWarning]
    assert first[0].filename == again[0].filename == __file__


def test_the_check_leaves_the_mesh_alone(tmp_path):
    m = _gyroid()
    m.render_volume()
    args = (m.voxel_data, *m.grid.res_vector, KERNEL['int8'], VS, VS, VS)
    files = [tmp_path / "with.stl", tmp_path / "without.stl"]
    meshes = []
    for path, stats in zip(files, ({}, None)):
        kernels.fused_stl_export(*args, str(path), stride=2, stats=stats)
        meshes.append(kernels.fused_mesh_export(*args, stride=2, stats=stats))
    assert files[0].read_bytes() == files[1].read_bytes()
    for a, b in zip(*meshes):
        assert np.array_equal(a, b)


# --- Following the advice ---------------------------------------------------

@pytest.mark.parametrize("part", [
    _gyroid, lambda v: _slot(0.25, v), lambda v: _slot(0.5, v),
    lambda v: _drilled(0.25, v), lambda v: _drilled(0.4, v),
], ids=['gyroid', 'slot_1', 'slot_2', 'drilled_2', 'drilled_3'])
def test_following_the_advice_ends_the_warnings(part, tmp_path):
    kw = {'mc_stride': 2}
    texts, voxel_size, asked = _closed(part(VS), tmp_path, **kw), VS, []
    while texts:
        if "Use mc_stride=1." in texts[0]:
            asked.append('mc_stride')
            kw['mc_stride'] = 1
        else:
            asked.append('voxel_size')
            assert "Use mc_stride" not in texts[0]
            voxel_size = float(re.search(
                r"voxel_size=(\S+) \(64 times", texts[0]).group(1))
        assert len(asked) <= 2, asked
        texts = _closed(part(voxel_size), tmp_path, **kw)
    assert asked in (['mc_stride'], ['mc_stride', 'voxel_size'])


@pytest.mark.parametrize("stride", [2, 3, 4])
@pytest.mark.parametrize("kind", ["slots of", "round holes of"])
def test_filter_first_keeps_the_gaps_it_is_advised_for(stride, kind):
    """The narrowest gap it promises, at several places and tilts."""
    grid = VoxelGrid((0, 64), (0, 64), (0, 64), voxel_size=1.0)
    stats = {'sealed_hollows': 0, 'closed_voxels': 900,
             'closed_in_block': 9999, 'closed_block': (0, 0, 0)}
    text = str(_seen(warn_if_closed, stats, grid, stride)[0].message)
    assert ("The default, without method='cdt', filter_first=False or "
            "lowpass_cutoff=0, is enough" in text)
    width = int(re.search(rf"{kind} (\d+)", text).group(1))
    first = str(_seen(warn_if_closed, stats, grid, stride, True)[0].message)
    assert "filter_first" not in first
    slot = {2: 3, 3: 5, 4: 6}[stride]
    assert (f"a slot needs about {slot} voxels, and a round hole "
            f"{2 * stride}," in first)
    rng = np.random.default_rng(stride)
    at = np.stack(np.indices((48, 48, 48)), axis=-1) - 23.5
    for turn in range(6):
        axes = np.eye(3) if turn < 3 else np.linalg.qr(
            rng.normal(size=(3, 3)))[0]
        x, y, z = np.moveaxis((at - rng.uniform(-3, 3, 3)) @ axes, -1, 0)
        gap = (abs(x) < width / 2 if kind == "slots of"
               else x**2 + y**2 < width**2 / 4)
        V = (abs(x) < 12) & (abs(y) < 12) & (abs(z) < 12) & ~gap
        field = kernels.fused_scale_convolve(
            np.packbits(V.ravel(order='F')), *V.shape, KERNEL['int8_fine'],
            stride=stride, filter_first=True)
        found = field_stats(V, field, stride)
        assert found['sealed_hollows'] == 0
        assert found['closed_in_block'] <= lost_allowed(stride)


# --- Ordinary solids --------------------------------------------------------

def _balls(r):
    m = None
    for x in (0, 1):
        for y in (0, 1):
            for z in (0, 1):
                ball = Sphere(r=r, voxel_size=VS).translate(
                    [2 * r * x, 2 * r * y, 2 * r * z])
                m = ball if m is None else m | ball
    return m


def _cylinder(h, r):
    return Cylinder(h=h, r=r, voxel_size=VS, center=True)


ORDINARY = {
    'cube': lambda: _cube(9.1),
    'turned_cube': lambda: _cube(7.3, center=True).rotate_x(33).rotate_y(21),
    'ball': lambda: Sphere(r=4, voxel_size=VS),
    'cone': lambda: Cylinder(h=8, r1=4, r2=0.0, voxel_size=VS).rotate_x(12),
    'tube': lambda: (_cylinder(8, 5) - _cylinder(20, 3)).rotate_x(40),
    'touching_balls': lambda: _balls(3.1),
    'touching_cylinders': lambda: (
        _cylinder(12, 3) | _cylinder(12, 3).translate([6, 0, 0])).rotate_x(25),
    'ball_on_plate': lambda: (
        Sphere(r=3, voxel_size=VS)
        | _cube([9, 9, 2], center=True).translate([0, 0, -4])),
    'notch': lambda: (_cube(9, center=True) - _cube(6, center=True)
                      .rotate_x(45).translate([0, 0, 5])).rotate_z(17),
}


@pytest.mark.parametrize("name", sorted(ORDINARY))
def test_ordinary_solids_stay_quiet(name, tmp_path):
    m = ORDINARY[name]()
    for stride in (1, 2, 3):
        for first in (False, True):
            assert not _closed(m, tmp_path, mc_stride=stride,
                               filter_first=first)


# --- The kernels' numbers against the plain ones ----------------------------

def _random_part(rng, stride, first):
    from scipy.ndimage import gaussian_filter
    shape = tuple(int(n) for n in rng.integers(3, 38, 3))
    if rng.random() < 0.5:
        V = rng.random(shape) < rng.choice([0.05, 0.5, 0.7, 0.9, 0.97])
    else:
        V = gaussian_filter(rng.random(shape), rng.uniform(0.5, 2)) > (
            rng.uniform(0.4, 0.52))
    field = kernels.fused_scale_convolve(
        np.packbits(V.ravel(order='F')), *shape,
        KERNEL['int8_fine' if first else 'int8'], stride=stride,
        filter_first=first)
    return V, np.asarray(field)


@pytest.mark.parametrize("stride", [1, 2, 3, 4])
@pytest.mark.parametrize("first", [False, True], ids=['sampled', 'smoothed'])
def test_kernels_and_numpy_agree(stride, first, tmp_path):
    rng = np.random.default_rng(10 * stride + first)
    sealed = filled = 0
    for _ in range(25):
        V, field = _random_part(rng, stride, first)
        plain = field_stats(V, field, stride)
        packed = np.packbits(V.ravel(order='F'))
        args = (packed, *V.shape, AS_IT_IS, 0.5, 0.6, 0.7)
        stl, mesh = {}, {}
        kernels.fused_stl_export(*args, str(tmp_path / "k.stl"),
                                 stride=stride, sdf_input=field, stats=stl)
        kernels.fused_mesh_export(*args, stride=stride, sdf_input=field,
                                  stats=mesh)
        for stats in (stl, mesh):
            assert set(stats) == set(plain) | {'volume'}
            for name, value in plain.items():
                assert stats[name] == (
                    pytest.approx(value, rel=1e-9, abs=1e-9)
                    if name == 'sealed_cells' else value), name
        sealed += plain['sealed_hollows'] > 0
        filled += plain['closed_voxels'] > 0
    assert filled                               # the test has something to see
    assert sealed or stride == 4


@pytest.mark.parametrize("first", [False, True], ids=['sampled', 'smoothed'])
@pytest.mark.parametrize("stride", [1, 2])
def test_a_large_sealed_hollow(stride, first):
    """Long rows of equal samples, a cup that opens late, and many rows."""
    x, y, z = np.stack(np.indices((90, 80, 100))) - np.array(
        [[[[33.2]]], [[[40.4]]], [[[36.3]]]])
    V = np.ones(x.shape, dtype=bool)
    V[[0, -1]] = V[:, [0, -1]] = V[:, :, [0, -1]] = False
    V &= x**2 + y**2 + z**2 > 29**2
    V[33, 41, :40] = False              # a thin hole into the ball
    V[70:85, 5:75, 12:] = False         # the cup
    field = np.asarray(kernels.fused_scale_convolve(
        np.packbits(V.ravel(order='F')), *V.shape,
        KERNEL['int8_fine' if first else 'int8'], stride=stride,
        filter_first=first))
    stats = {}
    kernels.fused_mesh_export(
        np.packbits(V.ravel(order='F')), *V.shape, AS_IT_IS, 1., 1., 1.,
        stride=stride, sdf_input=field, stats=stats)
    plain = field_stats(V, field, stride)
    assert stats['sealed_hollows'] == plain['sealed_hollows'] == 1
    assert stats['sealed_at'] == plain['sealed_at']
    assert stats['sealed_cells'] == pytest.approx(plain['sealed_cells'],
                                                  rel=1e-9)
    ball = 4 / 3 * np.pi * 29**3 / stride**3
    assert stats['sealed_cells'] == pytest.approx(ball, rel=0.03)


def _slow_closed(V, inside, stride):
    """Empty voxels whose cell, widened by one sample, holds only inside."""
    inside = np.pad(inside, ((0, 3),) * 3)
    count = 0
    for x, y, z in np.argwhere(~V):
        i, j, k = x // stride, y // stride, z // stride
        count += inside[i:i + 4, j:j + 4, k:k + 4].all()
    return count


@pytest.mark.parametrize("stride", [1, 2, 3])
def test_closed_voxels_against_a_plain_count(stride):
    rng = np.random.default_rng(stride)
    seen = 0
    for _ in range(8):
        V, field = _random_part(rng, stride, False)
        slow = _slow_closed(V, field > 0, stride)
        assert field_stats(V, field, stride)['closed_voxels'] == slow
        seen += slow
    assert seen


@pytest.mark.parametrize("empty", [False, True])
def test_connected_labels(empty):
    from scipy.ndimage import label
    rng = np.random.default_rng(4)
    for fill in (0.05, 0.15, 0.5, 0.85, 0.95):
        for shape in ((5, 9, 70), (131, 7, 6), (64, 20, 3), (1, 1, 1)):
            V = rng.random(shape) < fill
            points = np.stack([rng.integers(0, n, 300) for n in shape], 1)
            got = kernels.connected_labels(
                np.packbits(V.ravel(order='F')), *shape, points, empty=empty)
            kind = np.pad(V ^ empty, 1, constant_values=empty)
            want = label(kind, np.ones((3, 3, 3)))[0]
            outside = want[0, 0, 0]
            want = want[tuple(points.T + 1)]
            assert np.array_equal(got == -1, want == 0)
            if empty:
                assert np.array_equal(got == 0, want == outside)
            pairs = set(zip(got.tolist(), want.tolist()))
            assert len(pairs) == len(set(got)) == len(set(want))


def test_connected_labels_checks_the_size():
    with pytest.raises(ValueError, match="take 125 bytes"):
        kernels.connected_labels(np.zeros(100, np.uint8), 10, 10, 10,
                                 [[0, 0, 0]])


# --- The largest piece ------------------------------------------------------

def _dumbbell(bridge, gap=12):
    """Two blocks 28 voxels long, joined by a thin bridge."""
    V = np.zeros((28 * 2 + gap + 8, 36, 36), dtype=bool)
    V[4:32, 4:32, 4:32] = True
    V[32 + gap:60 + gap, 5:31, 5:31] = True
    V[32:32 + gap, 17:17 + bridge, 17:17 + bridge] = True
    return _model(V)


def _left_out(call, *args, **kw):
    return [str(w.message) for w in _seen(call, *args, **kw)
            if issubclass(w.category, ThinWallWarning)
            and "left out" in str(w.message)]


@pytest.mark.parametrize("missing", [(), FUSED + ('connected_labels',)],
                         ids=['fused', 'three_stage'])
@pytest.mark.parametrize("bridge", [1, 2])
def test_half_a_part_left_out_warns(bridge, missing, tmp_path, monkeypatch):
    m = _dumbbell(bridge)
    for name in missing:
        monkeypatch.setattr(kernels, name, None)
    path = str(tmp_path / "part.stl")
    assert not _left_out(m.export, path)
    text, = _left_out(m.export, path, only_largest_component=True)
    assert "only_largest_component=True left out 4" in text     # 46 %
    assert "1 piece (" in text
    x, y, z = map(float, re.search(
        r"around \((.*?), (.*?), (.*?)\)", text).groups())
    assert 57 <= x <= 59 and 17 <= y <= 19 and 17 <= z <= 19
    again, = _left_out(m.export, path, only_largest_component=True)
    assert again == text


def test_what_is_left_out_names_the_width_for_its_order(tmp_path):
    path = str(tmp_path / "part.stl")
    options = dict(mc_stride=2, only_largest_component=True)
    text, = _left_out(_dumbbell(1).export, path, filter_first=True, **options)
    assert "a wall needs about 3 voxels" in text
    text, = _left_out(_dumbbell(1).export, path, filter_first=False, **options)
    assert "a wall needs about 4 voxels" in text


def test_following_the_advice_keeps_the_part_whole(tmp_path):
    path = str(tmp_path / "part.stl")
    text, = _left_out(_dumbbell(2).export, path, only_largest_component=True)
    assert "Use mc_stride=1." in text
    assert not _left_out(_dumbbell(2).export, path, mc_stride=1,
                         only_largest_component=True)
    text, = _left_out(_dumbbell(1).export, path, mc_stride=1,
                      only_largest_component=True)
    assert "Use mc_stride=1." not in text and "voxel_size=0.25 (64" in text
    fine = np.kron(_dumbbell(1)._unpack_volume(),
                   np.ones((4, 4, 4), dtype=bool))
    assert not _left_out(_model(fine, 0.25).export, path, mc_stride=1,
                         only_largest_component=True)


def test_picking_one_of_several_bodies_is_quiet(tmp_path):
    """That is what only_largest_component is for."""
    V = _dumbbell(0)._unpack_volume().copy()
    path = str(tmp_path / "part.stl")
    assert not _left_out(_model(V).export, path, only_largest_component=True)


def test_crumbs_are_left_out_in_silence(tmp_path):
    V = _dumbbell(1)._unpack_volume().copy()
    V[45:] = False                      # the second block is now a stub
    assert not _left_out(_model(V).export, str(tmp_path / "part.stl"),
                         only_largest_component=True)


# --- A part that is thinner than a voxel ------------------------------------

@pytest.mark.parametrize("kw", [{}, {'only_largest_component': True}],
                         ids=['stl', 'mesh'])
def test_a_part_without_a_filled_voxel_says_why(kw, tmp_path):
    def rod(voxel_size):
        return Cylinder(h=5, r=0.05, voxel_size=voxel_size)
    path = str(tmp_path / "rod.stl")
    m = rod(0.1)        # and between four voxels, not on one
    m.grid = VoxelGrid((-0.1, 0.1), (-0.1, 0.1), (-0.1, 5.1), 0.1)
    seen = _seen(m.export, path, **kw)
    assert not m._unpack_volume().any()
    assert len(seen) == 1 and seen[0].filename == __file__
    text = str(seen[0].message)
    assert "The part is empty" in text and "None of its voxels" in text
    assert "voxel_size=0.1)" in text
    advised = float(re.search(r"try voxel_size=([\d.]+)", text).group(1))
    fine = rod(advised)
    assert not _seen(fine.export, path, mc_stride=1, **kw)
    assert fine._unpack_volume().any()


def test_a_lost_part_is_not_called_empty_of_voxels(tmp_path):
    V = np.zeros((24, 24, 24), dtype=bool)
    V[4:20, 4:20, 11] = True
    texts = [str(w.message) for w in
             _seen(_model(V).export, str(tmp_path / "part.stl"))]
    assert any("holds no triangles" in t for t in texts)
    assert not any("None of its voxels" in t for t in texts)
