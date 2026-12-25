"""The functions that exact=True uses are the shape that the voxels show."""
import numpy as np
import pytest

from voxelcad import Cube, Cylinder, GyroidCube, Sphere
from voxelcad.gyroid_cube import HyperWigglyGyroidCube, WigglyGyroidCube
from voxelcad.shape_tree import Shape, Voxels, has_exact, shape_of
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

V = 0.4


def ball(r=4):
    return Sphere(r, voxel_size=V)


def box(size=6, **kw):
    return Cube(size, voxel_size=V, **{'center': True, **kw})


def centers(model):
    axes = model.grid.compute_cell_center_ranges()
    return np.stack(np.meshgrid(*axes, indexing='ij'), axis=-1).reshape(-1, 3)


PARTS = {
    'box': lambda: box([6, 5, 4], center=False),
    'ball': ball,
    'cylinder': lambda: Cylinder(7, r=3, voxel_size=V),
    'cone': lambda: Cylinder(7, r1=3, r2=0, center=True, voxel_size=V),
    'gyroid': lambda: GyroidCube(8, lattice_param=[.25, .3, .2], phi=[.3, 0, 1],
                                 structure_param=0.1, thresh1=-.4, thresh2=.5,
                                 voxel_size=V),
    'gyroid_one_level': lambda: GyroidCube(8, lattice_param=.25, thresh1=.6,
                                           center=True, voxel_size=V),
    'wiggly': lambda: WigglyGyroidCube(8, lattice_param=.2, thresh1=-.3,
                                       thresh2=.3, w_freq=2, voxel_size=V),
    'hyperwiggly': lambda: HyperWigglyGyroidCube(
        8, lattice_param=.2, thresh1=-.3, thresh2=.3, w_freq=2, voxel_size=V),
    'squashed': lambda: Cylinder(7, r=3, voxel_size=V).scale(
        [1, .5, 1.4]).rotate([1, 2, 3], 40).translate([3, 4, 5]),
    'mirrored': lambda: Cylinder(7, r1=3, r2=1, voxel_size=V).scale([1, 1, -1]),
    'or': lambda: box() | ball().translate([3, 0, 0]),
    'and': lambda: box() & ball(),
    'sub': lambda: box() - ball().translate([3, 1, 0]),
    'xor': lambda: box() ^ ball(),
    'not': lambda: ~box(),
    'cut_with_not': lambda: box() & ~ball(3),
    'two_deep': lambda: (box() - ball(2)) | (box(3) ^ ball(2)).translate([4, 0, 0]),
}


def inside(model):
    """In or out by the functions, at the centers of the voxels."""
    value, _ = Shape(shape_of(model)).nearest(centers(model), 1.0)
    return value


@pytest.mark.parametrize('rendered', [False, True])
@pytest.mark.parametrize('name', PARTS)
def test_functions_agree_with_the_voxels(name, rendered):
    model = PARTS[name]()
    if not rendered:
        shape = Shape(shape_of(model))
    model.render_volume()
    if rendered:
        shape = Shape(shape_of(model))
    assert shape.exact.all()
    value, _ = shape.nearest(centers(model), 1.0)
    filled = model._unpack_volume().ravel()
    clear = np.abs(value) > 1e-6
    assert clear.mean() > 0.6
    np.testing.assert_array_equal((value < 0)[clear], filled[clear])


@pytest.mark.parametrize('kind', [GyroidCube, WigglyGyroidCube,
                                  HyperWigglyGyroidCube])
def test_a_shifted_lattice_is_shifted_in_both(kind):
    part = kind(8, lattice_param=.2, thresh1=-.4, thresh2=.4,
                phi=[.7, 1.1, .4], voxel_size=V)
    value, filled = inside(part), None
    part.render_volume()
    filled = part._unpack_volume().ravel()
    clear = np.abs(value) > 1e-6
    np.testing.assert_array_equal((value < 0)[clear], filled[clear])


def test_booleans_of_rendered_parts_keep_their_functions():
    a, b = box(), ball(3.2)
    b.grid = a.grid                      # what a shared grid does
    for part in (a, b):
        part.render_volume()
    for whole in (a | b, a & b, a - b, a ^ b, ~a):
        value, filled = inside(whole), whole._unpack_volume().ravel()
        clear = np.abs(value) > 1e-6
        np.testing.assert_array_equal((value < 0)[clear], filled[clear])


@pytest.mark.parametrize('name', ['box', 'ball', 'cone', 'gyroid', 'wiggly',
                                  'squashed'])
def test_slopes_and_distances(name):
    model = PARTS[name]()
    shape = Shape(shape_of(model))
    points = np.random.default_rng(1).permutation(centers(model))[:400] + .01
    for number in range(len(shape.exact)):
        surface = np.full(len(points), number)
        value, gradient = shape.on(points, surface)
        near = np.abs(value) < 0.05
        if not near.any():
            continue
        # It rises by one per length, straight away from the surface
        ahead, _ = shape.on(points[near] + 1e-5 * gradient[near], surface[near])
        np.testing.assert_allclose((ahead - value[near]) / 1e-5, 1, atol=.12)


class Bump(Cube):
    """Renders something else than the class it comes from."""

    def _render_numpy(self, grid, M4inv=None):
        return Sphere(2, voxel_size=V)._render_numpy(grid, M4inv)

    _render_cython = _render_numpy


def test_no_functions_where_the_voxels_are_something_else():
    array = VoxelModel(grid=VoxelGrid((0, 2), (0, 2), (0, 2), .5),
                       voxel_data=np.ones((4, 4, 4), bool))
    by_hand = box()
    by_hand.render_volume()
    by_hand.voxel_data = by_hand.voxel_data.copy()
    for model in (array, by_hand, Bump(6, voxel_size=V), array | by_hand,
                  array.translate([1, 0, 0])):
        assert not has_exact(shape_of(model))
    mixed = Shape(shape_of(array | box()))
    assert mixed.exact.tolist() == [False] + 6 * [True]
    # In and out of the array, by its voxels
    assert mixed.leaves[0].at(np.array([[1., 1, 1], [9, 9, 9]]))[0].tolist() \
        == [[-.5, .5]]


def test_only_shapes_near_a_point_count():
    """A union of many parts would take minutes otherwise."""
    many = ball(1)
    for i in range(1, 500):
        many = many | ball(1).translate([3 * i, 0, 0])
    shape = Shape(shape_of(many))
    points = np.array([[3 * 300 + 1.1, 0, 0], [3 * 300 + .4, 0, 0]])
    assert len(shape._near(points, .5)) == 1
    value, surface, close = shape.nearest(points, .5, 3)
    np.testing.assert_allclose(value, [.1, -.6])
    assert surface.tolist() == [300, 300]
    assert close.tolist() == [[300, -1, -1], [-1, -1, -1]]
