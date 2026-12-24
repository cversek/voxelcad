"""Features that are right alone, used together."""
import os

import numpy as np
import pytest

from voxelcad import (Cube, Cylinder, Sphere, GyroidCube, VoxelModel,
                      union_all)
from voxelcad.mesh_repair import closure_report, watertight_to_budget
from voxelcad.mfg import open_thin_walls, plaster_flow_check, pore_stats
from voxelcad.voxel_grid import VoxelGrid


def volume(part):
    part.render_volume()
    size = part.grid.compute_size_vector() / part.grid.res_vector
    return part._unpack_volume().sum() * np.prod(size)


def halved(part):
    """The part with the lower half of its voxels in x taken out by hand."""
    part.render_volume()
    V = part._unpack_volume().copy()
    V[:V.shape[0] // 2] = False
    part.voxel_data = np.packbits(V.ravel(order='F'))
    return part


# --- voxels put in by hand --------------------------------------------------

@pytest.mark.parametrize('use_cython', [True, False])
@pytest.mark.parametrize('ball', [
    lambda: Sphere(2, voxel_size=0.2),
    lambda: Sphere(2, voxel_size=0.2).translate([1, 0, 0]),
    lambda: Sphere(2, voxel_size=0.2) - Cube(9, voxel_size=0.2).translate([0, 0, 1]),
], ids=['shape', 'moved', 'boolean'])
def test_voxels_put_in_by_hand_are_the_part_everywhere(ball, use_cython,
                                                       monkeypatch):
    monkeypatch.setattr('voxelcad.environment.use_cython', use_cython)
    part = halved(ball())
    apart = Cube(1, voxel_size=0.2).translate([7, 7, 7])
    left = volume(part)
    assert left < 0.6 * volume(ball())
    assert volume(part.translate([0.4, 0, 0])) == pytest.approx(left, rel=1e-6)
    assert volume(part.rotate_z(180)) == pytest.approx(left, rel=0.02)
    assert volume(part.translate([1, 0, 0]).rotate_x(90)) == pytest.approx(
        left, rel=0.02)
    assert volume(part - apart) == pytest.approx(left, rel=0.02)
    assert volume(part | apart) == pytest.approx(left + 1, rel=0.03)


def test_voxels_put_in_by_hand_are_data_when_scaled_up():
    part = halved(Sphere(2, voxel_size=0.2))
    with pytest.warns(UserWarning, match='holds voxels'):
        part.scale(3)


def test_voxels_put_in_by_hand_outside_the_shape_count():
    ball = Sphere(2, voxel_size=0.2)
    ball.render_volume()
    ball.voxel_data = np.full_like(ball.voxel_data, 255)
    whole = np.prod(ball.grid.compute_size_vector())
    assert volume(ball.translate([5, 0, 0])) == pytest.approx(whole, rel=1e-3)
    assert volume(~ball) == 0


@pytest.mark.parametrize('use_cython', [True, False])
@pytest.mark.parametrize('layers', [1, 2, 5])
@pytest.mark.parametrize('axis', [0, 1, 2])
def test_an_array_full_to_its_edge_keeps_its_size(use_cython, layers, axis,
                                                  monkeypatch):
    """It grew by up to a voxel towards low x, y and z, and a single layer was
    1 mm thick."""
    monkeypatch.setattr('voxelcad.environment.use_cython', use_cython)
    shape = [6, 6, 6]
    shape[axis] = layers
    part = VoxelModel(
        grid=VoxelGrid(*((1, 1 + 0.4*n) for n in shape), voxel_size=0.4),
        voxel_data=np.ones(shape, dtype=bool))
    true, block = np.prod(shape) * 0.4**3, Cube(8, voxel_size=0.1, center=True)
    assert volume(part & block) == pytest.approx(true, rel=1e-5)
    assert volume(block - part) == pytest.approx(512 - true, rel=1e-5)
    assert volume(part.rotate_z(180)) == pytest.approx(true, rel=1e-5)
    assert volume(part.translate([0.13, -5, 2]) | block.translate(
        [20, 0, 0])) == pytest.approx(true + 512, rel=2e-3)


# --- the mesh of cubes ------------------------------------------------------

def test_the_volume_mesh_lies_where_the_surface_does():
    box = Cube(2, voxel_size=0.2).translate([10, 20, 30])
    assert box.render_volume_mesh().bounds == pytest.approx(
        (10, 12, 20, 22, 30, 32), abs=1e-3)


def test_the_volume_mesh_follows_new_voxels():
    ball = Sphere(2, voxel_size=0.2)
    full = ball.render_volume_mesh()
    assert ball.render_volume_mesh() is full
    assert halved(ball).render_volume_mesh().n_cells < 0.6 * full.n_cells


# --- files ------------------------------------------------------------------

@pytest.mark.parametrize('options', [
    {}, {'method': 'cdt'}, {'target_reduction': 0.5}, {'isovalue': 0.2},
    {'only_largest_component': True}, {'exact': True}], ids=str)
def test_compute_normals_holds_for_every_way_to_an_stl_file(tmp_path, options):
    box = Cube(4, voxel_size=0.2)
    for asked in (False, True):
        box.export(tmp_path / 'box.stl', compute_normals=asked, **options)
        normals = np.frombuffer(
            (tmp_path / 'box.stl').read_bytes()[84:], dtype=np.dtype(
                [('n', '<f4', 3), ('rest', 'V38')]))['n']
        assert normals.any() == asked


def _plate():
    return Cube([12, 12, 0.4], voxel_size=0.2).rotate_x(35)


def _balls():
    return union_all([Sphere(1, voxel_size=0.2).translate([3*i, 0, 0])
                      for i in range(12)])


@pytest.mark.parametrize('part, options, says', [
    (_balls, {'target_reduction': 0.999}, 'too much for this part'),
    (_plate, {'mc_stride': 4}, 'mesh'),
    (_plate, {'mc_stride': 4, 'only_largest_component': True}, 'mesh')],
    ids=str)
def test_a_warning_points_at_the_line_that_exports(tmp_path, part, options,
                                                   says):
    part = part()
    for way in (lambda: part.export(tmp_path / 'part.stl', **options),
                lambda: part.export(tmp_path / 'part.3mf', **options),
                lambda: part.render_surface_mesh(cache=False, **options)):
        with pytest.warns(UserWarning, match=says) as seen:
            way()
        assert {w.filename for w in seen} == {__file__}


def test_an_empty_part_has_no_gaps_without_the_kernel(tmp_path, monkeypatch):
    import voxelcad._kernels as kernels
    for name in ('compute_sdf_cdt', 'fused_mesh_export', 'fused_stl_export',
                 'convolve_sdf_spatial', 'sweep_mc_mesh'):
        monkeypatch.setattr(kernels, name, None)
    box = Cube(2, voxel_size=0.2)
    with pytest.warns(UserWarning) as seen:
        (box & box.translate([9, 0, 0])).export(tmp_path / 'x.stl', method='cdt')
    assert [str(w.message)[:17] for w in seen] == ['The part is empty']


def test_exact_faces_without_the_kernel(monkeypatch):
    import voxelcad._kernels as kernels
    for name in kernels.__all__:
        if name not in ('compute_cdt_field', 'kernel_error', 'build_advice',
                        'CYTHON_AVAILABLE', 'KERNEL_IMPORT_ERROR'):
            monkeypatch.setattr(kernels, name, None)
    mesh = Cube(5, voxel_size=0.25).render_surface_mesh(
        method='cdt', mc_stride=2, exact=True)
    assert mesh.volume == pytest.approx(125, rel=1e-4)


@pytest.mark.skipif(not os.path.exists('/dev/full'), reason='needs /dev/full')
@pytest.mark.parametrize('options', [
    {}, {'method': 'cdt'}, {'target_reduction': 0.5}], ids=str)
@pytest.mark.parametrize('voxel_size', [0.5, 0.05])
def test_a_full_disk_is_an_error(tmp_path, options, voxel_size):
    """The default export left half a file, and said nothing."""
    os.symlink('/dev/full', tmp_path / 'part.stl')
    with pytest.raises(OSError, match='No space left'):
        Sphere(4, voxel_size=voxel_size).export(tmp_path / 'part.stl',
                                                **options)


@pytest.mark.parametrize('ending', ['stl', '3mf'])
def test_a_mesh_given_to_a_model_is_written_to_either_format(tmp_path, ending):
    mesh = Sphere(3, voxel_size=0.2).render_surface_mesh()
    for part in (VoxelModel(), Cube(1, voxel_size=0.2)):
        part.pv_surf = mesh
        part.export(tmp_path / f'given.{ending}')
        back = VoxelModel.from_mesh(tmp_path / f'given.{ending}', voxel_size=0.2)
        assert volume(back) == pytest.approx(mesh.volume, rel=0.01)
        assert mesh.bounds == pytest.approx(part.pv_surf.bounds)


def test_a_part_rendered_by_numpy_is_reduced_without_opening(monkeypatch):
    """use_cython is for the voxels: the mesh is made by the kernel."""
    monkeypatch.setattr('voxelcad.environment.use_cython', False)
    walls = GyroidCube(5, lattice_param=0.6, thresh1=-0.25, thresh2=0.25,
                       voxel_size=0.1)
    small = walls.render_surface_mesh(mc_stride=2, target_reduction=0.85)
    assert closure_report(small)['watertight']


# --- voxels with three different sides ---------------------------------------

@pytest.mark.parametrize('size', [
    (0.1, 0.2, 0.05), (0.05, 0.2, 0.4), (0.4, 0.05, 0.05)], ids=str)
def test_faces_lie_between_voxels_whatever_their_sides(size):
    """The room around a part was one voxel in x, on every axis."""
    box = Cube(4, voxel_size=size)
    assert volume(box) == pytest.approx(64, rel=1e-6)
    assert box.render_surface_mesh().bounds == pytest.approx(
        (0, 4, 0, 4, 0, 4), abs=0.2 * max(size))


# --- the envelope of the checks ---------------------------------------------

def _lattice():
    return GyroidCube(8, lattice_param=0.5, thresh1=-0.4, thresh2=0.4,
                      center=True, voxel_size=0.2)


@pytest.mark.parametrize('envelope', [
    lambda: Cube(8, voxel_size=0.8, center=True),
    lambda: Cube(8, voxel_size=0.2, center=True) & Cube(
        30, voxel_size=0.2, center=True),
    lambda: Cube(4, voxel_size=0.7, center=True).scale(2),
], ids=['coarse', 'boolean', 'scaled'])
def test_an_envelope_counts_as_its_shape_not_its_grid(envelope):
    """Refused as larger than the solid, for the empty room around it."""
    same = Cube(8, voxel_size=0.2, center=True)
    for check in (pore_stats, lambda s, e: plaster_flow_check(s, e, None, 1.0)):
        assert check(_lattice(), envelope()) == check(_lattice(), same)


@pytest.mark.parametrize('part', [
    lambda size: Sphere(3, voxel_size=size).translate([0.3, 0, 0]),
    lambda size: Sphere(3, voxel_size=size) - Cylinder(
        9, r=1, center=True, voxel_size=size)], ids=['moved', 'boolean'])
def test_a_part_on_a_finer_grid_is_evaluated_there(part):
    fine = VoxelGrid((-4, 4), (-4, 4), (-4, 4), 0.1)
    coarse = part(0.6)
    before = coarse.render_on_grid(fine)
    assert np.array_equal(before, part(0.1).render_on_grid(fine))
    coarse.render_volume()          # nor does it matter what was rendered
    assert np.array_equal(before, coarse.render_on_grid(fine))


# --- parts of two halves, and voxels that are not quite those asked for ------

def _two_boxes():
    """One box, and its mirror image as a mesh that is turned inside out."""
    pv = pytest.importorskip('pyvista')
    box = pv.Box((1, 4, 0, 3, 0, 2)).triangulate().subdivide(4)
    other = box.copy()
    other.points[:, 0] *= -1        # and its triangles stay as they are
    return box.merge(other, merge_points=False).extract_surface()


def test_a_half_that_is_turned_inside_out_is_not_left_out():
    """The part came out as the other half alone, without a word."""
    both = _two_boxes()
    with pytest.raises(ValueError, match='which side is outside'):
        VoxelModel.from_mesh(both, voxel_size=0.1)
    right = both.clean().compute_normals(auto_orient_normals=True)
    assert volume(VoxelModel.from_mesh(right, voxel_size=0.1)) == (
        pytest.approx(36, rel=1e-3))


def test_a_budget_for_two_halves_that_face_opposite_ways():
    """"7.24e+12% of the volume gained": the two volumes came to nothing."""
    small = watertight_to_budget(_two_boxes(), target_tris=200)
    assert closure_report(small)['watertight'] and small.n_cells <= 200


@pytest.mark.parametrize('length', [10.0, 10.05, 9.93])
def test_a_wall_as_thick_as_asked_stays_whatever_the_part_measures(length):
    """10.05 mm are 101 voxels of 0.0995, and a wall of 0.6 mm was six of them:
    too thin by 0.5 %."""
    plate = Cube([length, 6, 1], voxel_size=0.1)
    wall = Cube([0.6, 6, 6], voxel_size=0.1).translate([4, 0, 0])
    part = plate | wall
    kept, _ = open_thin_walls(part, None, 0.6)
    assert kept.sum() == pytest.approx(part._unpack_volume().sum(), rel=0.02)
    gone, _ = open_thin_walls(part, None, 0.75)
    assert gone.sum() < 0.85 * kept.sum()
