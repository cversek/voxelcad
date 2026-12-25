"""Exported faces must lie where the solid's faces are, on every axis.

A mesh sample holds the value of a voxel CENTER, and with mc_stride=s only
every s-th voxel is sampled.  A face can therefore be found no better than
midway between two samples: (s - 1) / 2 voxels from the true face, plus a
little rounding from the smoothing filter.  Anything beyond that is an error
of the mapping from samples to world coordinates.
"""
import numpy as np
import pytest

import voxelcad._kernels as kernels
from voxelcad import Cube, Sphere
from voxelcad.utils.spectral import compute_butterworth_kernel

from .test_export_origin import read_binary_stl, bbox

VS = 0.25
SIZE = np.array([6.0, 8.25, 11.0])      # non-cubic; even and odd resolutions
CENTER = np.array([20.0, -7.0, 3.0])    # off-centre, different on each axis
LO, HI = CENTER - SIZE / 2, CENTER + SIZE / 2

FUSED = ('fused_stl_export', 'fused_mesh_export')
ALL_MESHING = FUSED + ('compute_sdf_cdt', 'convolve_sdf_spatial',
                       'fused_scale_convolve', 'sweep_mc_mesh')

# (label, export kwargs, kernels made unavailable)
PATHS = [
    ('fused_stl', {}, ()),
    ('fused_mesh', {'only_largest_component': True}, ()),
    ('three_stage', {}, FUSED),
    ('cdt_stl', {'method': 'cdt'}, ()),
    ('cdt_mesh', {'method': 'cdt', 'only_largest_component': True}, ()),
    ('cdt_three_stage', {'method': 'cdt'}, FUSED),
    ('cdt_numpy', {'method': 'cdt'}, ALL_MESHING),
]
all_paths = pytest.mark.parametrize(
    "kw,missing", [p[1:] for p in PATHS], ids=[p[0] for p in PATHS])
strides = pytest.mark.parametrize("stride", [1, 2, 3, 4])


def _box():
    return Cube(size=SIZE, voxel_size=VS, center=True).translate(CENTER)


def _export_bbox(model, tmp_path, monkeypatch, missing=(), **kw):
    model.render_volume()
    for name in missing:
        monkeypatch.setattr(kernels, name, None)
    fname = str(tmp_path / "part.stl")
    model.export(fname, **kw)
    return bbox(read_binary_stl(fname))


def face_tol(stride):
    """Sampling limit plus 0.16 strided voxel for the smoothing filter.

    A half-strided-voxel error on top of the sampling limit is well outside.
    """
    return ((stride - 1) / 2 + 0.16 * stride) * VS


@strides
@all_paths
def test_faces_within_sampling_limit(kw, missing, stride, tmp_path,
                                     monkeypatch):
    vmin, vmax = _export_bbox(_box(), tmp_path, monkeypatch, missing,
                              mc_stride=stride, **kw)
    tol = face_tol(stride)
    assert np.all(np.abs(vmin - LO) <= tol), (vmin - LO, tol)
    assert np.all(np.abs(vmax - HI) <= tol), (vmax - HI, tol)


def expected_faces(model, stride):
    """Midpoints between the last empty and first solid sample, per axis."""
    lo, hi = [], []
    for axis, centers in enumerate(model.grid.compute_cell_center_ranges()):
        c = centers[::stride]
        solid = c[(c > LO[axis]) & (c < HI[axis])]
        lo.append(solid[0] - stride * VS / 2)
        hi.append(solid[-1] + stride * VS / 2)
    return np.array(lo), np.array(hi)


@strides
@all_paths
def test_faces_midway_between_samples(kw, missing, stride, tmp_path,
                                      monkeypatch):
    """Tighter than the sampling limit: the sampling itself is accounted for,
    so a constant shift of a fraction of a strided voxel fails.  Only where the
    samples are taken first: the default lies closer to the box than this."""
    m = _box()
    vmin, vmax = _export_bbox(m, tmp_path, monkeypatch, missing,
                              mc_stride=stride, filter_first=False, **kw)
    lo, hi = expected_faces(m, stride)
    tol = 0.16 * stride * VS
    assert np.all(np.abs(vmin - lo) <= tol), (vmin - lo, tol)
    assert np.all(np.abs(vmax - hi) <= tol), (vmax - hi, tol)


@strides
@pytest.mark.parametrize("kw,missing", [p[1:] for p in PATHS[:3]],
                         ids=[p[0] for p in PATHS[:3]])
def test_faces_when_every_voxel_is_smoothed(kw, missing, stride, tmp_path,
                                            monkeypatch):
    """Closer than half a stride, wherever the box falls on the samples."""
    for shift in (0, 0.25, 0.5, 0.75):
        by = shift * stride * VS
        vmin, vmax = _export_bbox(_box().translate([by, 0, 0]), tmp_path,
                                  monkeypatch, missing, mc_stride=stride, **kw)
        off = np.concatenate([vmin - LO, vmax - HI]) - [by, 0, 0, by, 0, 0]
        assert np.abs(off).max() <= {1: 0.2, 2: 0.4, 3: 0.9, 4: 1.3}[stride] * VS


def test_default_export_of_a_centered_cube(tmp_path, monkeypatch):
    """The reported case: bounds were about -4.55 .. +5.75."""
    m = Cube(size=10, center=True, voxel_size=0.25)
    vmin, vmax = _export_bbox(m, tmp_path, monkeypatch)
    assert np.all(np.abs(vmin + 5) <= 0.15), vmin
    assert np.all(np.abs(vmax - 5) <= 0.15), vmax


@pytest.mark.parametrize("kw", [{}, {'method': 'cdt'}], ids=['fused', 'cdt'])
def test_csg_difference_stride1(kw, tmp_path, monkeypatch):
    m = (Cube(size=SIZE, voxel_size=VS, center=True)
         - Sphere(r=2, voxel_size=VS))
    vmin, vmax = _export_bbox(m, tmp_path, monkeypatch, mc_stride=1, **kw)
    assert np.all(np.abs(vmin + SIZE / 2) <= face_tol(1)), vmin
    assert np.all(np.abs(vmax - SIZE / 2) <= face_tol(1)), vmax


@pytest.mark.skipif(kernels.fused_mesh_export is None,
                    reason="fused kernel not compiled")
@pytest.mark.parametrize("stride", [1, 2, 3])
def test_cdt_mesh_has_no_stray_surface(stride):
    """A small block far from the border of a large grid.  The field outside
    the grid used to be -128, which rang through the filter and put loose
    surface at the grid border."""
    n = 60
    V = np.zeros((n, n, n), dtype=bool)
    V[24:36, 24:36, 24:36] = True
    packed = np.packbits(V.ravel(order='F'))
    kern = compute_butterworth_kernel(order=4, cutoff=0.25, radius=3)
    sdf = kernels.compute_sdf_cdt(packed, n, n, n, stride)
    verts, _ = kernels.fused_mesh_export(
        packed, n, n, n, kern['int8'], 1.0, 1.0, 1.0,
        stride=stride, sdf_input=sdf)
    assert verts.min() >= 24 - stride and verts.max() <= 36 + stride


@strides
def test_cdt_grid_samples_sit_at_voxel_centers(stride):
    m = _box()
    grid = m.render_cdt_grid(mc_stride=stride)
    pts = np.asarray(grid.points)[np.asarray(grid['cdt_distance']) > 0]
    lo, hi = expected_faces(m, stride)
    half = stride * VS / 2
    assert np.allclose(pts.min(axis=0), lo + half, atol=1e-4)
    assert np.allclose(pts.max(axis=0), hi - half, atol=1e-4)


@pytest.mark.parametrize("stride", [0, -1, 1.5, float('nan')])
def test_cdt_grid_refuses_a_stride_that_makes_no_sense(stride):
    """0 ended Python itself, and 1.5 gave a part of twice the size."""
    with pytest.raises(ValueError, match="mc_stride"):
        Cube(4, voxel_size=0.5).render_cdt_grid(mc_stride=stride)


@pytest.mark.parametrize("stride", [1, 2])
def test_cdt_grid_gives_true_distances(stride):
    """It counted steps: too few for flat voxels, too short on a slant, and
    never more than 127."""
    def off(part, true):
        grid = part.render_cdt_grid(mc_stride=stride)
        near = np.abs(true(grid.points)) < 12
        return np.abs(grid["cdt_distance"] - true(grid.points))[near].max()

    step = 0.2 * stride
    ball = Sphere(r=8, voxel_size=0.2)
    assert off(ball, lambda p: 8 - np.linalg.norm(p, axis=1)) < step
    flat = Cube([20, 20, 10], center=True, voxel_size=[0.4, 0.4, 0.8])

    def box(p):
        out = np.abs(p) - [10, 10, 5]
        return -np.linalg.norm(out.clip(0), axis=1) - out.max(axis=1).clip(
            max=0)
    assert off(flat, box) < 0.8 * stride
    long = Cube([60, 4, 60], center=True, voxel_size=0.2) | Cube(
        40, center=True, voxel_size=0.2)
    grid = long.render_cdt_grid(mc_stride=stride)
    middle = grid.find_closest_point([0, 0, 0])
    assert grid["cdt_distance"][middle] == pytest.approx(20, abs=step)
