"""isovalue moves the surface by a distance, and export honours its options."""
import itertools
import sys
import warnings

import numpy as np
import pytest
import pyvista as pv

import voxelcad._kernels as kernels
from voxelcad import Cube, Cylinder, Sphere
from voxelcad.mesh_repair import closure_report

VS = 0.2
FUSED = ('fused_mesh_export',)
ALL = FUSED + ('sweep_mc_mesh', 'convolve_sdf_spatial', 'compute_sdf_cdt')


def own_radius(ball):
    """Of the voxels: the grid can make a ball a little larger than asked."""
    ball.render_volume()
    voxel = np.prod(ball.grid.voxel_size_vector.astype('float64'))
    return (ball._unpack_volume().sum() * voxel * 0.75 / np.pi) ** (1 / 3)


def surface(model, distance, **kw):
    return model.render_surface_mesh(isovalue=distance, method='cdt',
                                     cache=False, **kw)


def radii(mesh, center=(0, 0, 0)):
    return np.linalg.norm(mesh.points - np.asarray(center), axis=1)


@pytest.mark.parametrize('stride', [1, 2])
@pytest.mark.parametrize('missing', [(), FUSED, ALL],
                         ids=['fused', 'three_stage', 'no_kernels'])
@pytest.mark.parametrize('distance', [1.0, 0.5, -0.5, -1.5])
def test_a_ball_changes_its_radius_by_the_distance(
        distance, missing, stride, monkeypatch):
    """In every direction, so slanted parts of the surface move as far."""
    for name in missing:
        monkeypatch.setattr(kernels, name, None)
    ball = Sphere(r=3, voxel_size=VS)
    mesh = surface(ball, distance, mc_stride=stride)
    r, want = radii(mesh), own_radius(ball) - distance
    assert r.mean() == pytest.approx(want, abs=0.15 * VS * stride)
    assert np.abs(r - want).max() < 0.5 * VS * stride
    assert closure_report(mesh)['watertight']


@pytest.mark.parametrize('voxel_size', [0.1, 0.4])
def test_the_distance_does_not_depend_on_the_voxels(voxel_size):
    mesh = surface(Sphere(r=4, voxel_size=voxel_size), 1.0)
    assert radii(mesh).mean() == pytest.approx(3, abs=0.2 * voxel_size)


def test_a_part_far_from_the_origin_grows_in_place():
    center = (30, -7, 4)
    mesh = surface(Sphere(r=2, voxel_size=VS).translate(center), -1.0)
    assert radii(mesh, center).mean() == pytest.approx(3, abs=0.15 * VS)


@pytest.mark.parametrize('missing', [(), FUSED], ids=['fused', 'three_stage'])
def test_a_sharp_filter_leaves_no_holes_deep_inside(missing, monkeypatch):
    """Its weights add up to 740, and 127 times that is more than 16 bits."""
    for name in missing:
        monkeypatch.setattr(kernels, name, None)
    side = 240
    mesh = Cube(side, voxel_size=1.0, center=True).render_surface_mesh(
        method='cdt', lowpass_order=8, cache=False)
    assert np.abs(mesh.points).max(axis=1).min() > side / 2 - 3


def test_the_filter_order_counts_without_the_streaming_kernel(monkeypatch):
    monkeypatch.setattr(kernels, 'fused_mesh_export', None)
    soft, sharp = (Cube(4, voxel_size=VS, center=True).render_surface_mesh(
        method='cdt', lowpass_order=order) for order in (1, 4))
    assert abs(radii(soft).max() - radii(sharp).max()) > 0.05


def test_voxels_that_are_not_cubes():
    ball = Sphere(r=3, voxel_size=(0.1, 0.2, 0.3))
    assert len(set(np.round(ball.grid.voxel_size_vector, 3))) == 3
    for distance in (0.8, -0.8):
        r = radii(surface(ball, distance))
        assert r.mean() == pytest.approx(3 - distance, abs=0.06)
        assert np.abs(r - (3 - distance)).max() < 0.25


def test_a_box_shrinks_with_sharp_corners_and_grows_with_round_ones():
    box = Cube(6, voxel_size=VS, center=True)
    small, large = surface(box, 1.0), surface(box, -1.0)
    corner = np.sqrt(3)
    assert small.bounds[1] == pytest.approx(2, abs=0.3 * VS)
    assert radii(small).max() == pytest.approx(2 * corner, abs=VS)
    assert large.bounds[1] == pytest.approx(4, abs=0.3 * VS)
    assert radii(large).max() == pytest.approx(
        radii(surface(box, 0.0)).max() + 1, abs=0.5 * VS)


def test_a_shaft_grown_by_a_clearance_makes_its_bore():
    """What the option is for."""
    shaft = Cylinder(h=8, r=2, voxel_size=0.1, center=True)
    mesh = surface(shaft, -0.25)
    side = mesh.points[np.abs(mesh.points[:, 2]) < 3]
    assert np.hypot(side[:, 0], side[:, 1]).mean() == pytest.approx(
        2.25, abs=0.02)


def test_moving_inward_past_the_middle_leaves_nothing():
    assert surface(Sphere(r=2, voxel_size=VS), 2.5).n_cells == 0


@pytest.mark.parametrize('method', ['auto', 'cdt'])
def test_an_exported_offset_is_the_offset(tmp_path, method):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        Sphere(r=3, voxel_size=VS).export(
            str(tmp_path / 's.stl'), method=method, isovalue=1.0)
    mesh = pv.read(tmp_path / 's.stl')
    assert radii(mesh).mean() == pytest.approx(2, abs=0.3 * VS)


def test_fast_smooth_with_an_offset_says_what_it_does():
    with pytest.warns(UserWarning, match='Falling back to CDT'):
        mesh = Sphere(r=3, voxel_size=VS).render_surface_mesh(
            isovalue=1.0, method='fast_smooth')
    assert radii(mesh).mean() == pytest.approx(2, abs=0.15 * VS)


def test_without_scipy_the_error_names_what_to_install(monkeypatch):
    monkeypatch.setitem(sys.modules, 'scipy.ndimage', None)
    ball = Sphere(r=3, voxel_size=VS)
    with pytest.raises(ImportError, match='pip install scipy'):
        surface(ball, 1.0)
    assert ball.render_surface_mesh().n_cells > 0, "the part itself needs none"


# --- export ---

@pytest.mark.parametrize('method', ['auto', 'fast_smooth', 'cdt'])
def test_export_reduces_the_triangles_as_asked(tmp_path, method):
    ball = Sphere(r=3, voxel_size=VS)
    ball.export(str(tmp_path / 'full.stl'), method=method)
    ball.export(str(tmp_path / 'small.stl'), method=method,
                target_reduction=0.75)
    full, small = (pv.read(tmp_path / f'{n}.stl') for n in ('full', 'small'))
    assert small.n_cells == pytest.approx(0.25 * full.n_cells, rel=0.02)
    assert small.volume == pytest.approx(full.volume, rel=0.01)


# --- solids that do not meet ---

@pytest.mark.parametrize('move', [
    m for m in itertools.product((0, 4, 5, 9), repeat=3) if any(m)])
def test_solids_that_do_not_meet_have_an_empty_intersection(move):
    """The boxes touch at 4, and at 5 their grids, which have a margin, do."""
    a = Cube(4, voxel_size=0.5)
    b = a.translate(move)
    for both in (a & b, b & a):
        both.render_volume()
        assert not both._unpack_volume().any()
        assert both.render_surface_mesh().n_cells == 0
        assert closure_report(both.render_surface_mesh())['n_faces'] == 0


def test_an_empty_intersection_works_on_in_a_tree():
    a = Cube(4, voxel_size=0.5)
    nothing = a & a.translate([9, 0, 0])
    whole = nothing | a
    whole.render_volume()
    a.render_volume()
    solid = float(np.prod(whole.grid.voxel_size_vector))
    assert whole._unpack_volume().sum() * solid == pytest.approx(
        a._unpack_volume().sum() * float(np.prod(a.grid.voxel_size_vector)),
        rel=0.05)
