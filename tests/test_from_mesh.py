"""VoxelModel.from_mesh: a closed surface turned into voxels."""
import warnings

import numpy as np
import pytest
import pyvista as pv

from voxelcad import Cube, Cylinder, GyroidCube, Sphere, mesh_fill
from voxelcad.voxel_model import VoxelModel


def surface(points, faces):
    faces = np.asarray(faces)
    return pv.PolyData(np.asarray(points, dtype='float32'), np.column_stack(
        [np.full(len(faces), 3), faces]))


def filled(model):
    model.render_volume()
    return model._unpack_volume()


def centers(model):
    return np.stack(np.meshgrid(*model.grid.compute_cell_center_ranges(),
                                indexing='ij'), axis=-1).reshape(-1, 3)


def turns_around(points, mesh):
    """How often the surface goes round each point: the sum of the solid
    angles of its triangles. Slow, and has nothing in common with rays."""
    t = np.asarray(mesh.points, float)[mesh.faces.reshape(-1, 4)[:, 1:]]
    total = np.zeros(len(points))
    for a, b, c in t:
        a, b, c = a - points, b - points, c - points
        la, lb, lc = (np.linalg.norm(v, axis=1) for v in (a, b, c))
        top = np.einsum('ij,ij->i', a, np.cross(b, c))
        low = (la * lb * lc + np.einsum('ij,ij->i', a, b) * lc
               + np.einsum('ij,ij->i', b, c) * la
               + np.einsum('ij,ij->i', c, a) * lb)
        total += 2 * np.arctan2(top, low)
    return np.rint(total / (4 * np.pi)).astype(int)


def same_as_by_angles(mesh, voxel_size):
    model = VoxelModel.from_mesh(mesh, voxel_size=voxel_size)
    # The surface is moved by a hair, or the centers the other way
    wanted = turns_around(centers(model) + mesh_fill.NUDGE*voxel_size, mesh) > 0
    np.testing.assert_array_equal(filled(model).ravel(), wanted)
    return model


def test_a_box_is_filled_to_its_faces():
    model = VoxelModel.from_mesh(pv.Box((1, 3, -2, 0, 5, 5.5)).triangulate(),
                                 voxel_size=0.1)
    # With an empty voxel all round, as every primitive has
    assert filled(model).shape == (22, 22, 7)
    assert filled(model)[1:-1, 1:-1, 1:-1].all()
    assert filled(model).sum() == 20 * 20 * 5
    np.testing.assert_allclose(model.grid.xlim, (0.9, 3.1), atol=1e-6)
    np.testing.assert_allclose(model.grid.ylim, (-2.1, 0.1), atol=1e-6)
    np.testing.assert_allclose(model.grid.zlim, (4.9, 5.6), atol=1e-6)


def test_boxes_not_triangulated_are_taken_too():
    assert filled(VoxelModel.from_mesh(pv.Box(), voxel_size=0.2)).sum() == 1000


def test_the_global_voxel_size_is_the_default(monkeypatch):
    import voxelcad.environment as ENV
    monkeypatch.setattr(ENV, 'voxel_size', 0.5)
    assert filled(VoxelModel.from_mesh(pv.Box())).sum() == 64


@pytest.mark.parametrize("seed", range(6))
def test_ragged_parts_turned_anyhow_as_counted_by_angles(seed):
    rng = np.random.default_rng(seed)
    V = np.zeros((9, 9, 9), bool)
    V[1:-1, 1:-1, 1:-1] = rng.random((7, 7, 7)) < 0.5
    from voxelcad.voxel_grid import VoxelGrid
    part = VoxelModel(grid=VoxelGrid((0, 9), (0, 9), (0, 9), voxel_size=1.0),
                      voxel_data=V)
    mesh = part.render_surface_mesh(lowpass_cutoff=0.45)
    mesh = mesh.rotate_vector(rng.normal(size=3), rng.uniform(0, 360))
    assert filled(same_as_by_angles(mesh, 0.7)).any()


def test_centers_on_edges_and_corners_are_counted_once():
    """An octahedron with corners, edges and faces right on voxel centers."""
    points = [[4, 0, 0], [-4, 0, 0], [0, 4, 0], [0, -4, 0], [0, 0, 4],
              [0, 0, -4]]
    faces = [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
             [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    grid_on = np.arange(-4, 5)
    x, y, z = np.meshgrid(grid_on, grid_on, grid_on, indexing='ij')
    far = np.abs(x) + np.abs(y) + np.abs(z)
    # Eight voxels of 1 between -4 and 4 have centers on the halves: shift
    mesh = surface(np.array(points) + 0.5, faces)
    from voxelcad.voxel_grid import VoxelGrid
    grid = VoxelGrid((-4, 5), (-4, 5), (-4, 5), voxel_size=1.0)
    got = filled(VoxelModel.from_mesh(mesh, grid=grid))
    assert got[far < 4].all() and not got[far > 4].any()


def test_a_center_on_a_face_belongs_to_the_side_it_starts():
    """So two boxes side by side never share a voxel, nor leave one out."""
    from voxelcad.voxel_grid import VoxelGrid
    grid = VoxelGrid((0, 6), (0, 6), (0, 6), voxel_size=1.0)
    left = filled(VoxelModel.from_mesh(pv.Box((0.5, 3.5) * 3), grid=grid))
    wanted = np.zeros((6, 6, 6), bool)
    wanted[:3, :3, :3] = True
    np.testing.assert_array_equal(left, wanted)
    for axis in range(3):
        bounds = [0.5, 3.5] * 3
        bounds[2 * axis:2 * axis + 2] = 3.5, 5.5
        right = filled(VoxelModel.from_mesh(pv.Box(bounds), grid=grid))
        assert not (left & right).any()
        assert (left | right).any(axis=axis).sum() == 9
        assert (left | right).sum() == 9 * 5


@pytest.mark.parametrize("turn", [
    None, ((0, 0, 1), 45), ((1, 0, 0), 45), ((0, 1, 0), 45), ((1, 1, 1), 120)],
    ids=['straight', 'z', 'x', 'y', 'corner'])
@pytest.mark.parametrize("far", [0, 3000])
def test_a_wall_on_voxel_centers_comes_back_flat(turn, far):
    """An STL has its points in single precision, so those of one wall lie a
    little to both sides of the centers.  All of them count as filled, or none.
    """
    from voxelcad.voxel_grid import VoxelGrid
    size, middle = 0.2, far + 0.1
    side = np.full(3, 2.0)
    if turn and turn[1] == 45:
        side[np.array(turn[0]) == 0] = np.sqrt(2)
    box = pv.Cube(x_length=2*side[0], y_length=2*side[1], z_length=2*side[2])
    box = box.triangulate().subdivide(4)
    if turn:
        box = box.rotate_vector(*turn)
    points = np.asarray(box.points, float) + middle
    noise = np.random.default_rng(1).integers(-3, 4, points.shape)
    points = points.astype('float32')
    points += noise * np.spacing(points)
    grid = VoxelGrid(*[(far - 5, far + 5)] * 3, voxel_size=size)
    part = VoxelModel.from_mesh(pv.PolyData(points, box.faces), grid=grid)
    got, at = filled(part).ravel(), centers(part) - middle
    # The six walls, as directions away from the middle
    walls = np.concatenate([np.eye(3), -np.eye(3)])
    if turn:
        walls = np.asarray(pv.PolyData(walls).rotate_vector(*turn).points)
    beyond = at @ walls.T - np.tile(side, 2)
    np.testing.assert_array_equal(got[(beyond < -0.01).all(axis=1)], True)
    np.testing.assert_array_equal(got[(beyond > 0.01).any(axis=1)], False)
    seen = []
    for wall in range(6):
        others = np.delete(beyond, wall, axis=1)
        on = (np.abs(beyond[:, wall]) < 0.01) & (others < -0.01).all(axis=1)
        assert on.sum() > 50
        assert len(np.unique(got[on])) == 1
        seen.append(got[on][0])
    # Two opposite walls: one is filled and one not, so the width is right
    assert all(seen[i] != seen[i + 3] for i in range(3))


@pytest.mark.parametrize("far, voxel_size", [(20000, 0.2), (500000, 0.1)])
def test_a_part_in_double_precision_keeps_its_place_anywhere(far, voxel_size):
    """Found by THM: it lay up to 6 voxels off."""
    middle = far + 0.03
    box = pv.Cube(x_length=2, y_length=2, z_length=2)
    points = np.asarray(box.points, float) + [middle, 0, 0]
    box = pv.PolyData(points, box.faces)
    assert box.points.dtype == float
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        model = VoxelModel.from_mesh(box, voxel_size=voxel_size)
    lay = centers(model)[filled(model).ravel()]
    np.testing.assert_allclose(lay.mean(axis=0), [middle, 0, 0],
                               atol=0.51 * voxel_size)
    # In single precision that is not known, and it says so
    if far == 500000:
        box.points = points.astype('float32')
        with pytest.warns(UserWarning, match='near the origin'):
            VoxelModel.from_mesh(box, voxel_size=voxel_size)


def test_a_cavity_stays_empty_and_pieces_stay_apart():
    part = (Sphere(3, voxel_size=0.2) - Sphere(2, voxel_size=0.2)
            | Cube(2, voxel_size=0.2).translate([5, 0, 0]))
    mesh = part.render_surface_mesh()
    model = VoxelModel.from_mesh(mesh, voxel_size=0.2)
    inside = filled(model)
    volume = inside.sum() * np.prod(model.grid.voxel_size_vector)
    assert volume == pytest.approx(mesh.volume, rel=0.01)
    distance = np.linalg.norm(centers(model), axis=1).reshape(inside.shape)
    assert not inside[distance < 1.8].any()
    assert inside[(distance > 2.2) & (distance < 2.8)].all()


def test_overlapping_shells_are_one_solid():
    ball = Sphere(2, voxel_size=0.2).render_surface_mesh()
    both = ball.merge(ball.translate([1.5, 0, 0]), merge_points=False)
    model = same_as_by_angles(both.decimate(0.9), 0.4)
    assert filled(model)[filled(model).shape[0] // 2].any()


@pytest.mark.parametrize("make", [
    lambda: Sphere(3, voxel_size=0.1),
    lambda: Cylinder(h=4, r=2, voxel_size=0.1),
    lambda: GyroidCube(4, lattice_param=0.3, thresh1=-0.5, thresh2=0.5,
                       voxel_size=0.05)], ids=['ball', 'rod', 'gyroid'])
def test_there_and_back(make, tmp_path):
    part = make()
    part.export(str(tmp_path / 'p.stl'), mc_stride=1)
    back = VoxelModel.from_mesh(tmp_path / 'p.stl',
                                voxel_size=float(part.grid.voxel_size[0]))
    ours, theirs = filled(part), filled(back)
    assert theirs.sum() * np.prod(back.grid.voxel_size_vector) == \
        pytest.approx(ours.sum() * np.prod(part.grid.voxel_size_vector),
                      rel=0.02)


def test_an_imported_part_can_be_edited():
    box = VoxelModel.from_mesh(pv.Box((-2, 2, -2, 2, -1, 1)), voxel_size=0.1)
    drilled = box - Cylinder(h=4, r=1, voxel_size=0.1, center=True)
    moved = drilled.translate([10, 0, 0])
    mesh = moved.render_surface_mesh()
    assert mesh.volume == pytest.approx(32 - 2 * np.pi, rel=0.01)
    assert mesh.center[0] == pytest.approx(10, abs=0.05)


def test_a_surface_turned_inside_out_is_the_same_solid():
    ball = Sphere(2, voxel_size=0.2).render_surface_mesh()
    faces = ball.faces.reshape(-1, 4)[:, [0, 1, 3, 2]]
    out = pv.PolyData(ball.points, faces)
    np.testing.assert_array_equal(
        filled(VoxelModel.from_mesh(out, voxel_size=0.2)),
        filled(VoxelModel.from_mesh(ball, voxel_size=0.2)))


def test_far_from_the_origin():
    ball = Sphere(2, voxel_size=0.2).render_surface_mesh()
    model = VoxelModel.from_mesh(ball.translate([5000, -5000, 5000]),
                                 voxel_size=0.2)
    volume = filled(model).sum() * np.prod(model.grid.voxel_size_vector)
    assert volume == pytest.approx(ball.volume, rel=0.02)


def test_unequal_voxels():
    ball = Sphere(3, voxel_size=0.2).render_surface_mesh()
    model = VoxelModel.from_mesh(ball, voxel_size=(0.1, 0.2, 0.3))
    volume = filled(model).sum() * np.prod(model.grid.voxel_size_vector)
    assert volume == pytest.approx(ball.volume, rel=0.01)


@pytest.mark.parametrize("make", [
    lambda: Sphere(3, voxel_size=0.2).render_surface_mesh(),
    lambda: pv.Box((0, 3, 0, 5, 0, 4)).triangulate().rotate_x(20)],
    ids=['small triangles', 'wide triangles'])
def test_many_slabs_and_blocks_give_the_same(make, monkeypatch):
    mesh = make()
    one = filled(VoxelModel.from_mesh(mesh, voxel_size=0.15))
    monkeypatch.setattr(mesh_fill, 'CELLS', 1)
    monkeypatch.setattr(mesh_fill, 'CROSSINGS', 50)
    np.testing.assert_array_equal(
        one, filled(VoxelModel.from_mesh(mesh, voxel_size=0.15)))


def test_an_open_surface_is_refused():
    ball = Sphere(2, voxel_size=0.2).render_surface_mesh()
    with pytest.raises(ValueError, match='not closed.* 3 open'):
        VoxelModel.from_mesh(pv.PolyData(
            ball.points, ball.faces.reshape(-1, 4)[1:]), voxel_size=0.2)


def test_a_patch_turned_over_is_refused():
    ball = Sphere(2, voxel_size=0.2).render_surface_mesh()
    faces = ball.faces.reshape(-1, 4).copy()
    side = ball.cell_centers().points[:, 0] > 1
    faces[side] = faces[side][:, [0, 1, 3, 2]]
    with pytest.raises(ValueError, match='which side is outside'):
        VoxelModel.from_mesh(pv.PolyData(ball.points, faces), voxel_size=0.2)


def test_nothing_and_nowhere_are_refused():
    with pytest.raises(ValueError, match='no triangles'):
        VoxelModel.from_mesh(pv.PolyData(), voxel_size=0.2)
    box = pv.Box().triangulate()
    box.points[0, 0] = np.nan
    grid = Cube(1, voxel_size=0.2).grid
    for where in {'voxel_size': 0.2}, {'grid': grid}:
        with pytest.raises(ValueError, match='finite'):
            VoxelModel.from_mesh(box, **where)
    with pytest.raises(TypeError, match='one or the other'):
        VoxelModel.from_mesh(pv.Box(), voxel_size=0.2, grid=grid)
