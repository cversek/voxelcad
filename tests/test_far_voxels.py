"""A feature that is gone must not hide behind the solid it stands on.

A filled voxel is FAR when no sample within 3 samples of its cell is inside the
mesh.  Sound parts have next to none, thin tips of sharp edges included, so a
few in one place tell that a post, a fin or a skin is missing.
"""
import subprocess
import sys
import warnings

import numpy as np
import pytest

import voxelcad._kernels as kernels
from voxelcad import GyroidCube
from voxelcad.mesh_check import (ThinWallWarning, far_allowed, field_stats,
                                 lost_allowed, warn_if_lost)
from voxelcad.utils.spectral import compute_butterworth_kernel
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

from .test_export_face_position import all_paths


pytestmark = pytest.mark.usefixtures('sampled_first')

COUNTS = ('far_voxels', 'far_in_block', 'far_block', 'missing_in_block',
          'missing_block')


def _model(V):
    grid = VoxelGrid(*[(0, n) for n in V.shape], voxel_size=1.0)
    return VoxelModel(grid=grid, voxel_data=V)


def _seen(model, path, **kw):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        model.export(str(path / "part.stl"), **kw)
    return [str(w.message) for w in seen
            if issubclass(w.category, ThinWallWarning)]


def _axes(n):
    return np.indices((n, n, n)) + 0.5


# --- The count --------------------------------------------------------------

def _slow_far(V, inside, stride):
    """Filled voxels without an inside sample within 3 samples of their cell.

    `inside` has a border of one sample. Returns them block by block.
    """
    blocks = {}
    for at in np.argwhere(V):
        cell = at // stride
        # samples cell - 3 .. cell + 4, one later in the padded field
        box = tuple(slice(max(c - 2, 0), c + 6) for c in cell)
        if not inside[box].any():
            key = tuple(int(c) for c in cell // 8)
            blocks[key] = blocks.get(key, 0) + 1
    return blocks


def _scattered(shape, seed, share):
    rng = np.random.default_rng(seed)
    V = rng.random(shape) < share
    for _ in range(3):
        at = [int(rng.integers(0, max(n - 6, 1))) for n in shape]
        V[tuple(slice(a, a + int(rng.integers(2, 7))) for a in at)] = True
    V[-1, -1, -1] = V[0, 0, 0] = True           # the first and the last bit
    return V


def _kernel_stats(V, stride, kern, path):
    packed = np.packbits(V.ravel(order='F'))
    stl, mesh = {}, {}
    kernels.fused_stl_export(packed, *V.shape, kern, 1., 1., 1.,
                             str(path / "k.stl"), stride=stride, stats=stl)
    kernels.fused_mesh_export(packed, *V.shape, kern, 1., 1., 1.,
                              stride=stride, stats=mesh)
    assert [stl[c] for c in COUNTS] == [mesh[c] for c in COUNTS]
    return packed, stl


@pytest.mark.parametrize("shape", [(37, 30, 41), (64, 21, 30), (9, 70, 26),
                                   (65, 33, 71)], ids=str)
@pytest.mark.parametrize("stride", [1, 2, 3, 4, 10])
def test_the_kernels_against_a_slow_and_plain_count(shape, stride, tmp_path):
    kern = compute_butterworth_kernel(4, 0.45, 3)['int8']
    for seed, share in ((0, 0.003), (1, 0.0003)):
        V = _scattered(shape, seed, share)
        packed, stats = _kernel_stats(V, stride, kern, tmp_path)
        field = np.asarray(kernels.fused_scale_convolve(
            packed, *shape, kern, stride=stride))
        blocks = _slow_far(V, field > 0, stride)
        assert stats['far_voxels'] == sum(blocks.values())
        assert stats['far_in_block'] == max(blocks.values(), default=0)
        assert blocks.get(stats['far_block'], 0) == stats['far_in_block']
        plain = field_stats(V, field, stride)
        assert [plain[c] for c in COUNTS] == [stats[c] for c in COUNTS]
        assert stats['far_voxels'] <= stats['lost_voxels']


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("gap", [2, 3, 4])
def test_near_ends_after_three_samples(axis, side, gap, tmp_path):
    """One voxel, `gap` cells away from the last sample inside a block."""
    stride = 2
    V = np.zeros((60, 60, 60), dtype=bool)
    V[20:41, 20:41, 20:41] = True               # samples 10 .. 20 are filled
    kern = np.zeros((7, 7, 7), dtype=np.int8)
    kern[3, 3, 3] = 127                         # so inside = filled
    # cell p lies between samples p and p + 1
    cell = 20 + gap if side > 0 else 9 - gap
    at = [30, 30, 30]
    at[axis] = cell * stride + 1                # off the samples: no mesh
    V[tuple(at)] = True
    stats = _kernel_stats(V, stride, kern, tmp_path)[1]
    assert stats['lost_voxels'] == 1
    assert stats['far_voxels'] == (gap > 3)


def test_a_sample_on_the_surface_is_not_inside(tmp_path):
    """The mean of two voxels: 0 where one of them is filled."""
    kern = np.zeros((7, 7, 7), dtype=np.int8)
    kern[3, 3, 3] = kern[3, 3, 4] = 60
    V = np.zeros((40, 40, 40), dtype=bool)
    V[4:14, 4:14, 4:14] = V[30, 30, 30] = True
    packed, stats = _kernel_stats(V, 1, kern, tmp_path)
    field = np.asarray(kernels.fused_scale_convolve(packed, 40, 40, 40, kern,
                                                    stride=1))
    assert (field[29:33, 29:33, 29:33] == 0).any()
    assert stats['far_voxels'] == 1
    assert field_stats(V, field, 1)['far_voxels'] == 1


def test_a_part_that_vanished_is_all_far(tmp_path):
    V = np.zeros((40, 40, 40), dtype=bool)
    V[5:35, 5:35, 21] = True
    kern = compute_butterworth_kernel(4, 0.25, 3)['int8']
    stats = _kernel_stats(V, 2, kern, tmp_path)[1]
    assert stats['far_voxels'] == stats['filled_voxels'] == V.sum()


def test_an_empty_volume_has_none(tmp_path):
    V = np.zeros((20, 20, 20), dtype=bool)
    kern = compute_butterworth_kernel(4, 0.25, 3)['int8']
    stats = _kernel_stats(V, 2, kern, tmp_path)[1]
    assert (stats['far_voxels'], stats['far_in_block']) == (0, 0)


# --- What it finds ----------------------------------------------------------

def _on_a_block(name, n=64):
    """A block of 40 x 40 x 15 voxels, and a small thin feature on it."""
    V = np.zeros((n, n, n), dtype=bool)
    V[8:48, 8:48, 5:20] = True
    feature = np.zeros_like(V)
    # Samples lie at the even voxels
    feature[{
        'post': np.s_[28:30, 28:30, 20:40],
        'thin post': np.s_[29, 29, 20:40],
        'posts 12 apart': np.s_[11:48:12, 11:48:12, 20:40],
        'narrow fin': np.s_[29, 26:31, 20:32],
        'pin on the side': np.s_[48:61, 27, 11],
        'bridge': np.s_[17:40, 27, 33],
    }[name]] = True
    if name == 'bridge':
        V[13:17, 25:29, 20:36] = V[40:44, 25:29, 20:36] = True
    return V, feature


@pytest.mark.parametrize("name", ['post', 'thin post', 'posts 12 apart',
                                  'narrow fin', 'pin on the side', 'bridge'])
def test_a_missing_feature_on_a_big_block_warns(name, tmp_path):
    """Too few voxels for the count of lost ones in a block."""
    block, feature = _on_a_block(name)
    kern = compute_butterworth_kernel(4, 0.25, 3)['int8']
    stats = _kernel_stats(block | feature, 2, kern, tmp_path)[1]
    alone = _kernel_stats(block, 2, kern, tmp_path)[1]
    assert stats['volume'] - alone['volume'] < 0.25 * feature.sum()
    assert stats['lost_in_block'] <= lost_allowed(2)
    assert len(_seen(_model(block | feature), tmp_path)) == 1
    assert not _seen(_model(block), tmp_path)


@all_paths
def test_every_mesh_path_finds_a_missing_post(kw, missing, tmp_path,
                                              monkeypatch):
    block, post = _on_a_block('thin post')
    for name in missing:
        monkeypatch.setattr(kernels, name, None)
    assert len(_seen(_model(block | post), tmp_path, mc_stride=2, **kw)) == 1


def test_it_says_what_and_where(tmp_path):
    block, post = _on_a_block('post')
    message, = _seen(_model(block | post), tmp_path)
    assert "missing from the mesh" in message
    assert "around (24, 24, 40)" in message or "around (24, 24, 24)" in message
    assert "Use mc_stride=1." in message


# --- What stays silent ------------------------------------------------------

def _sound(name, n=60):
    x, y, z = _axes(n)
    c = n / 2
    p, q, r = x - c, y - c, z - c
    if name.startswith('wedge'):
        degrees, turn = (float(t) for t in name.split()[1:])
        a = np.radians(turn)
        q, r = q * np.cos(a) - r * np.sin(a), q * np.sin(a) + r * np.cos(a)
        return ((abs(r) < (x - 4) * np.tan(np.radians(degrees / 2)))
                & (x < n - 4) & (abs(q) < c - 4))
    if name == 'cylinders touching':
        return ((np.hypot(p - 9, q) < 9) | (np.hypot(p + 7, q) < 7)) & (
            abs(r) < 20)
    if name == 'balls touching':
        return ((np.sqrt((p - 9)**2 + q * q + r * r) < 9)
                | (np.sqrt((p + 7)**2 + q * q + r * r) < 7))
    return (np.hypot(q, r) < (x - 4) * np.tan(np.radians(15))) & (x < n - 4)


@pytest.mark.parametrize("name", [
    'wedge 15 0', 'wedge 15 45', 'wedge 20 20', 'wedge 30 45',
    'cylinders touching', 'balls touching', 'needle of 30 degrees'])
@pytest.mark.parametrize("kw", [{}, {'filter_first': True}],
                         ids=['today', 'filter_first'])
def test_sharp_and_touching_parts_stay_silent(name, kw):
    from voxelcad.offset import smooth_samples
    V = _sound(name)
    kern = compute_butterworth_kernel(4, 0.25, 3)
    kern = kern['int8_fine' if kw else 'int8']
    field = smooth_samples(V, kern, 2, **kw)
    assert field_stats(V, field, 2)['missing_in_block'] == 0


@pytest.mark.parametrize("stride,limit", [(1, 2), (2, 4), (3, 13), (4, 32)])
def test_the_limit(stride, limit):
    assert int(far_allowed(stride)) == limit < lost_allowed(stride)
    grid = VoxelGrid((0, 64), (0, 64), (0, 64), voxel_size=1.0)
    stats = {'volume': 1000.0, 'filled_voxels': 1000, 'lost_voxels': 40,
             'lost_in_block': 40 if stride > 1 else 14, 'block': (0, 0, 0),
             'missing_in_block': limit, 'missing_block': (1, 0, 0)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_if_lost(stats, grid, stride)
    stats['missing_in_block'] = limit + 1
    place = rf"around \({12 * stride}, {4 * stride}, {4 * stride}\)"
    with pytest.warns(ThinWallWarning, match=place) as seen:
        warn_if_lost(stats, grid, stride)
    assert len(seen) == 1
    # Both counts speak: still one warning, at the place of the far voxels
    stats['lost_in_block'] = 10**6
    with pytest.warns(ThinWallWarning, match=place) as seen:
        warn_if_lost(stats, grid, stride)
    assert len(seen) == 1


# --- Loose crumbs -----------------------------------------------------------

def _with_piece(size, at=(6, 6, 50)):
    """A block, and a flat loose piece of `size` voxels far from it."""
    V = _on_a_block('post')[0]
    cells = np.argwhere(np.ones((9, 9, 1), dtype=bool))[:size]
    # On the odd layer, where no sample lies
    V[tuple((cells + at).T)] = True
    V[:, :, 50] = False
    V[tuple((cells + at + (0, 0, 1)).T)] = True
    return V


@pytest.mark.parametrize("size,speaks", [(5, False), (50, False), (63, False), (64, True),
                                         (80, True)])
def test_a_loose_crumb_is_not_missed(size, speaks, tmp_path):
    V = _with_piece(size)
    stats = _kernel_stats(V, 2, compute_butterworth_kernel(
        4, 0.25, 3)['int8'], tmp_path)[1]
    assert stats['far_voxels'] == size
    assert bool(stats['missing_in_block']) == speaks
    if size <= lost_allowed(2):         # the count of lost voxels is silent
        assert not _seen(_model(V), tmp_path)


@pytest.mark.parametrize("crumb", [(6, 6, 50), (28, 28, 45)],
                         ids=['elsewhere', 'same_block'])
def test_a_crumb_does_not_hide_a_missing_post(crumb, tmp_path):
    """The crumb makes the fullest block, the post is what matters."""
    block, post = _on_a_block('post')
    V = block | post
    x, y, z = crumb
    V[x:x + 7, y + 4:y + 11, z + 1 - z % 2] = True
    message, = _seen(_model(V), tmp_path)
    assert "around (24, 24," in message


def test_a_crumb_in_the_next_block_changes_nothing(tmp_path):
    block, post = _on_a_block('thin post')
    V = block | post
    V[33:39, 26:32, 45] = True          # 36 voxels, more than the post has
    message, = _seen(_model(V), tmp_path)
    assert "around (24, 24, 40)" in message


def test_a_crumb_across_two_blocks_stays_silent(tmp_path):
    V = _on_a_block('post')[0]
    V[27:39, 5, 51] = True              # 5 voxels in one block, 7 in the next
    kern = compute_butterworth_kernel(4, 0.25, 3)['int8']
    stats = _kernel_stats(V, 2, kern, tmp_path)[1]
    assert stats['far_in_block'] == 7 and stats['missing_in_block'] == 0


def test_a_piece_that_leaves_the_window_is_no_crumb(tmp_path):
    """A wire of 40 voxels is longer than the look around a block."""
    V = _on_a_block('post')[0]
    V[6:46, 5, 51] = True
    assert len(_seen(_model(V), tmp_path)) == 1


@pytest.mark.parametrize("blocks,speaks", [(2, True), (3, False)])
def test_crumbs_in_very_many_places_are_worth_a_word(blocks, speaks, tmp_path,
                                                     monkeypatch):
    """To look at every one of them could take longer than the mesh."""
    from voxelcad import mesh_check
    V = _on_a_block('post')[0]
    for x in (2, 18, 34):               # three blocks, 8 voxels in each
        V[x:x + 8, 3, 51] = True
    kern = compute_butterworth_kernel(4, 0.25, 3)['int8']
    monkeypatch.setattr(mesh_check, 'CRUMB_BLOCKS', blocks)
    stats = _kernel_stats(V, 2, kern, tmp_path)[1]
    assert stats['missing_in_block'] == (8 if speaks else 0)
    assert len(_seen(_model(V), tmp_path)) == speaks


def test_crumbs_at_the_edge_of_the_grid(tmp_path):
    V = np.zeros((41, 43, 45), dtype=bool)
    V[14:30, 14:30, 14:30] = True
    for corner in np.ndindex(2, 2, 2):
        at = [c * (n - 2) for c, n in zip(corner, V.shape)]
        V[tuple(slice(a, a + 2) for a in at)] = True
    kern = compute_butterworth_kernel(4, 0.25, 3)['int8']
    stats = _kernel_stats(V, 2, kern, tmp_path)[1]
    assert stats['far_voxels'] > 0 and stats['missing_in_block'] == 0


def test_the_lattice_with_loose_corners_stays_silent(tmp_path):
    m = GyroidCube(10.1, lattice_param=0.5, thresh1=-0.5, thresh2=0.5,
                   center=True, voxel_size=0.1)
    assert not _seen(m, tmp_path)
    stats = field_stats_of(m)
    assert stats['far_voxels'] > 0 and stats['missing_in_block'] == 0


def field_stats_of(model, stride=2):
    model.render_volume()
    V = np.array(model._unpack_volume())
    kern = compute_butterworth_kernel(4, 0.25, 3)['int8']
    return field_stats(V, np.asarray(kernels.fused_scale_convolve(
        np.packbits(V.ravel(order='F')), *V.shape, kern, stride=stride)),
        stride)


_GUARD = """
import ctypes, mmap, sys
import numpy as np
from voxelcad._kernels import fused_mesh_export
kern = np.zeros((7, 7, 7), np.int8)
kern[3, 3, 3] = 127
page = mmap.PAGESIZE
libc = ctypes.CDLL(None, use_errno=True)
tried = 0
for rx in range(57, 73):
    for ry, rz, stride in ((5, 7, 2), (12, 7, 3), (7, 19, 2), (6, 6, 5)):
        V = np.zeros((rx, ry, rz), bool)
        V[1::9, -1, -1] = V[1::7, 1, 1] = True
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
        fused_mesh_export(view, rx, ry, rz, kern, 1., 1., 1., stride=stride,
                          stats=stats)
        assert 0 <= stats['far_voxels'] <= stats['lost_voxels'] <= V.sum()
        tried += 1
print('read', tried)
"""


@pytest.mark.skipif(sys.platform == 'win32', reason="needs mprotect")
def test_nothing_is_read_past_the_volume():
    run = subprocess.run([sys.executable, '-c', _GUARD], capture_output=True,
                         text=True)
    if run.returncode == 77:
        pytest.skip("mprotect refused")
    assert run.returncode == 0, run.stderr[-500:]
    assert run.stdout.strip() == 'read 64'


def test_the_default_order(tmp_path):
    """A post that the default loses is found there too."""
    x, y, z = _axes(64)
    block = (abs(x - 32) < 20) & (abs(y - 32) < 20) & (z < 20) & (z > 6)
    post = (abs(x - 32.5) < 1) & (abs(y - 32.5) < 1) & (z > 6) & (z < 56)
    text, = _seen(_model(block | post), tmp_path, filter_first=True)
    assert "Part of the solid is missing" in text
    assert not _seen(_model(block), tmp_path, filter_first=True)
