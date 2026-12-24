"""Smoothing every voxel and then keeping every mc_stride-th one.

By default the voxels are sampled first and the samples smoothed, so a wall
between two samples is not seen at all.  With filter_first=True the filter sees
every voxel.
"""
import itertools

import numpy as np
import pytest

import voxelcad._kernels as kernels
from voxelcad import Cube, Sphere
from voxelcad._kernels import fused_scale_convolve
from voxelcad.mesh_repair import closure_report
from voxelcad.offset import smooth_samples
from voxelcad.utils.spectral import compute_butterworth_kernel
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

needs_kernel = pytest.mark.skipif(fused_scale_convolve is None,
                                  reason="Cython kernels not compiled")
KERNEL = compute_butterworth_kernel(order=4, cutoff=0.25, radius=3)['int8']


def plain(V, kernel, stride, filter_first):
    """One weight at a time over whole arrays; outside the grid is empty."""
    step = 1 if filter_first else stride
    r = [n // 2 for n in kernel.shape]
    P = np.pad(np.where(V, 1, -1), [(n * step, n * step) for n in r],
               constant_values=-1)
    acc = np.zeros([-(-n // stride) for n in V.shape], dtype=np.int64)
    for d in np.ndindex(*kernel.shape):
        at = tuple(slice(k * step, k * step + n, stride)
                   for k, n in zip(d, V.shape))
        acc += int(kernel[d]) * P[at]
    return np.pad(np.clip(acc, -128, 127), 1, constant_values=-128)


def smoothed(V, kernel, stride, **options):
    return fused_scale_convolve(np.packbits(V.ravel(order='F')), *V.shape,
                                kernel, stride=stride, **options)


def lopsided(seed, shape=(7, 7, 7)):
    """A filter with no symmetry, which shows an axis that is turned round."""
    return np.random.default_rng(seed).integers(
        -20, 21, shape).astype(np.int8)


# --- the kernel ---------------------------------------------------------------

@needs_kernel
@pytest.mark.parametrize("stride", [1, 2, 3, 4])
@pytest.mark.parametrize("shape", [(16, 9, 11), (17, 10, 8), (23, 7, 13),
                                   (5, 21, 6), (2, 3, 40), (1, 1, 1),
                                   (64, 5, 5), (71, 6, 9)])
def test_against_plain_numpy(shape, stride):
    rng = np.random.default_rng(sum(shape) + stride)
    for fill in (0.03, 0.5, 0.97):
        V = rng.random(shape) < fill
        for kernel in (KERNEL, lopsided(stride)):
            got = smoothed(V, kernel, stride, filter_first=True)
            assert got.dtype == np.int8 and got.flags.c_contiguous
            np.testing.assert_array_equal(
                got, plain(V, kernel, stride, True))


@needs_kernel
@pytest.mark.parametrize("size", [(1, 1, 1), (3, 5, 7), (7, 3, 1), (9, 7, 5),
                                  (11, 3, 3)])
def test_filters_of_other_sizes(size):
    V = np.random.default_rng(1).random((19, 12, 15)) < 0.4
    kernel = lopsided(2, size)
    for stride in (1, 2, 3):
        np.testing.assert_array_equal(
            smoothed(V, kernel, stride, filter_first=True),
            plain(V, kernel, stride, True))


@needs_kernel
@pytest.mark.parametrize("filter_first", [False, True])
def test_the_number_of_threads_changes_nothing(filter_first):
    V = np.random.default_rng(3).random((37, 26, 31)) < 0.5
    want = plain(V, KERNEL, 2, filter_first)
    for n in (1, 2, 3, 7):
        np.testing.assert_array_equal(
            smoothed(V, KERNEL, 2, filter_first=filter_first, n_threads=n),
            want)


@needs_kernel
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_sampling_first_is_still_the_default(stride):
    V = np.random.default_rng(4).random((22, 17, 19)) < 0.5
    for kernel in (KERNEL, lopsided(5)):
        got = smoothed(V, kernel, stride)
        np.testing.assert_array_equal(got, plain(V, kernel, stride, False))
        np.testing.assert_array_equal(
            got, smoothed(V, kernel, stride, filter_first=False))


@pytest.mark.parametrize("stride", [1, 2, 3])
@pytest.mark.parametrize("filter_first", [False, True])
def test_the_way_without_the_kernel_gives_the_same(stride, filter_first):
    V = np.random.default_rng(6).random((13, 16, 11)) < 0.5
    np.testing.assert_array_equal(
        smooth_samples(V, KERNEL, stride, filter_first),
        plain(V, KERNEL, stride, filter_first))


# --- the meshes ---------------------------------------------------------------

def plate(n, at, gap=False, size=40):
    """A wall of n voxels from voxel `at` on, or a block with such a slot."""
    V = np.zeros((size,) * 3, dtype=bool)
    V[6:34, 6:34, at:at + n] = True
    if gap:
        block = np.zeros_like(V)
        block[6:34, 6:34, 6:34] = True
        V = block & ~V
    grid = VoxelGrid((0, size), (0, size), (0, size), voxel_size=1.0)
    return VoxelModel(grid=grid, voxel_data=V)


@needs_kernel
@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("at", [16, 17])
def test_a_wall_of_three_voxels_keeps_its_volume(n, at):
    """Wherever it lies on the samples."""
    mesh = plate(n, at).render_surface_mesh(mc_stride=2, filter_first=True)
    assert mesh.volume == pytest.approx(28 * 28 * n, rel=0.15)
    assert closure_report(mesh)['watertight']


@needs_kernel
@pytest.mark.parametrize("at", [16, 17])
def test_a_slot_of_three_voxels_stays_open(at):
    part = plate(3, at, gap=True)
    mesh = part.render_surface_mesh(mc_stride=2, filter_first=True)
    # The slot cuts the block in two
    assert len(mesh.split_bodies()) == 2


@needs_kernel
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_faces_stay_where_they_are(stride):
    part = Cube([12, 12.6, 13.2], voxel_size=0.2).translate([5, -3, 1])
    b = np.array(part.render_surface_mesh(
        mc_stride=stride, filter_first=True).bounds)
    want = np.array([5, 17, -3, 9.6, 1, 14.2])
    assert np.abs(b - want).max() <= 0.2 * ((stride - 1) / 2 + 0.15 * stride)


@needs_kernel
@pytest.mark.parametrize("stride", [1, 2])
def test_export_and_render_make_the_same_mesh(tmp_path, stride):
    import pyvista as pv
    part = Sphere(3, voxel_size=0.2) - Cube([0.6, 9, 9], center=True,
                                            voxel_size=0.2)
    path = str(tmp_path / "part.stl")
    part.export(path, mc_stride=stride, filter_first=True)
    saved = pv.read(path)
    mesh = part.render_surface_mesh(mc_stride=stride, filter_first=True)
    assert saved.n_cells == mesh.n_cells
    assert saved.volume == pytest.approx(mesh.volume, rel=1e-5)
    assert closure_report(saved)['watertight']


@needs_kernel
def test_one_voxel_a_sample_is_the_same_either_way():
    part = Sphere(3, voxel_size=0.25)
    a, b = (part.render_surface_mesh(mc_stride=1, filter_first=f, cache=False)
            for f in (False, True))
    np.testing.assert_allclose(sorted(map(tuple, a.points)),
                               sorted(map(tuple, b.points)), atol=1e-5)


@needs_kernel
def test_the_cached_mesh_is_not_taken_for_the_other():
    part = plate(3, 17)
    first = part.render_surface_mesh(mc_stride=2, filter_first=False)
    second = part.render_surface_mesh(mc_stride=2, filter_first=True)
    assert abs(first.volume - second.volume) > 1


@needs_kernel
@pytest.mark.parametrize("missing", [
    ('fused_stl_export',), ('fused_stl_export', 'fused_mesh_export'),
    ('fused_stl_export', 'fused_mesh_export', 'fused_scale_convolve')])
def test_every_way_round_a_missing_kernel(monkeypatch, tmp_path, missing):
    import pyvista as pv
    want = plate(3, 17).render_surface_mesh(mc_stride=2, filter_first=True)
    for name in missing:
        monkeypatch.setattr(kernels, name, None)
    path = str(tmp_path / "part.stl")
    plate(3, 17).export(path, mc_stride=2, filter_first=True)
    assert pv.read(path).volume == pytest.approx(want.volume, rel=0.01)


@needs_kernel
@pytest.mark.parametrize("isovalue", [-1.0, 0.5])
def test_an_offset_starts_from_the_same_surface(isovalue):
    pytest.importorskip("scipy")
    mesh = plate(3, 17).render_surface_mesh(
        mc_stride=2, isovalue=isovalue, filter_first=True)
    thick = mesh.bounds[5] - mesh.bounds[4]
    assert thick == pytest.approx(3 - 2 * isovalue, abs=0.6)


def test_it_does_not_go_with_the_distance_field():
    part = Sphere(2, voxel_size=0.5)
    with pytest.raises(ValueError, match="filter_first"):
        part.render_surface_mesh(method='cdt', filter_first=True)
    with pytest.raises(ValueError, match="filter_first"):
        part.export("never_written.stl", method='cdt', filter_first=True)


@needs_kernel
def test_the_warning_counts_the_mesh_that_was_made(recwarn):
    """A wall that is whole now is not warned about, one that is lost is."""
    from voxelcad import ThinWallWarning
    for at in (16, 17):
        plate(3, at).render_surface_mesh(mc_stride=2, filter_first=True)
    assert not [w for w in recwarn if w.category is ThinWallWarning]
    with pytest.warns(ThinWallWarning):
        plate(1, 17).render_surface_mesh(mc_stride=4, filter_first=True)


def test_walls_in_every_direction():
    """Tilted walls of three voxels keep most of their volume too."""
    if fused_scale_convolve is None:
        pytest.skip("Cython kernels not compiled")
    at = np.indices((44,) * 3) - 21.5
    ball = (at**2).sum(axis=0) < 17**2
    grid = VoxelGrid((0, 44), (0, 44), (0, 44), voxel_size=1.0)
    for normal in itertools.product((0, 1), (0, 1, 2), (1, 3)):
        u = np.array(normal) / np.linalg.norm(normal)
        for shift in (0.0, 0.5, 1.0):
            V = ball & (np.abs(np.tensordot(u, at, 1) - shift) <= 1.5)
            mesh = VoxelModel(grid=grid, voxel_data=V).render_surface_mesh(
                mc_stride=2, filter_first=True)
            assert mesh.volume > 0.8 * V.sum(), (normal, shift)
