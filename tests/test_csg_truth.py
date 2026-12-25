"""Booleans and transforms in any order, against the shape itself.

Each random tree is built twice: as a part, and as a plain formula for the
points inside.  The voxels of the part must be the formula at their centers,
and nothing of the shape may lie outside its grid.
"""
import warnings

import numpy as np
import pytest

import voxelcad.environment as ENV
from voxelcad import Cube, Cylinder, GyroidCube, Sphere, VoxelModel
from voxelcad.mesh_repair import closure_report
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import CSGModel


@pytest.fixture(params=['cython', 'numpy'], autouse=True)
def dispatch(request, monkeypatch):
    if request.param == 'cython' and not ENV.use_cython:
        pytest.skip("Cython kernels not compiled")
    monkeypatch.setattr(ENV, 'use_cython', request.param == 'cython')
    return request.param


# --- The shape as a formula -------------------------------------------------

def corners_box(box, M):
    if (box[0] > box[1]).any():
        return box                      # empty wherever it is moved
    p = np.array([[x, y, z, 1] for x in box[:, 0] for y in box[:, 1]
                  for z in box[:, 2]]) @ M.T
    return np.array([p[:, :3].min(0), p[:, :3].max(0)])


class Leaf:
    def __init__(self, inside, low, high):
        self.inside, self.low_high = inside, np.array([low, high], float)

    def box(self, M):
        return corners_box(self.low_high, M)


class Moved:
    def __init__(self, shape, M):
        self.shape, self.M, self.back = shape, M, np.linalg.inv(M)

    def inside(self, p):
        return self.shape.inside(p @ self.back[:3, :3].T + self.back[:3, 3])

    def box(self, M):
        return self.shape.box(M @ self.M)


class Both:
    def __init__(self, op, a, b):
        self.op, self.a, self.b = op, a, b

    def inside(self, p):
        a, b = self.a.inside(p), self.b.inside(p)
        return {'|': a | b, '&': a & b, '^': a ^ b, '-': a & ~b}[self.op]

    def box(self, M):
        a, b = self.a.box(M), self.b.box(M)
        if self.op == '-':
            return a
        if self.op == '&':
            both = np.array([np.maximum(a[0], b[0]), np.minimum(a[1], b[1])])
            return both if (both[0] <= both[1]).all() else np.array(
                [[np.inf] * 3, [-np.inf] * 3])
        return np.array([np.minimum(a[0], b[0]), np.maximum(a[1], b[1])])


class Rest(Leaf):
    """What the box of a shape holds besides the shape."""
    def __init__(self, shape):
        self.of = shape
        low, high = shape.box(np.eye(4))
        super().__init__(lambda p: ((p > low) & (p < high)).all(1)
                         & ~shape.inside(p), low, high)


# --- The same tree as a part and as a formula -------------------------------

def a_leaf(R, vs):
    kind, c = R.integers(4), bool(R.integers(2))
    if kind == 0:
        s = R.uniform(0.8, 4, 3)
        low = -s / 2 if c else np.zeros(3)
        return (Cube(s, voxel_size=vs, center=c),
                Leaf(lambda p: ((p >= low) & (p <= low + s)).all(1),
                     low, low + s))
    if kind == 1:
        r = R.uniform(0.6, 2)
        return (Sphere(r, voxel_size=vs),
                Leaf(lambda p: (p ** 2).sum(1) <= r * r, [-r] * 3, [r] * 3))
    if kind == 2:
        h, r1, r2 = R.uniform([1, 0.4, 0.4], [5, 1.5, 1.5])
        z0, r = -h / 2 if c else 0.0, max(r1, r2)

        def cone(p):
            t = (p[:, 2] - z0) / h
            return ((t >= 0) & (t <= 1)
                    & (np.hypot(p[:, 0], p[:, 1]) <= r1 + (r2 - r1) * t))
        return (Cylinder(h, r1=r1, r2=r2, center=c, voxel_size=vs),
                Leaf(cone, [-r, -r, z0], [r, r, z0 + h]))
    s, k = R.uniform(2, 4), 0.4 * np.pi
    low = -s / 2 if c else 0.0

    def gyroid(p):
        x, y, z = k * p.T
        F = (np.cos(x) * np.sin(y) + np.cos(y) * np.sin(z)
             + np.cos(z) * np.sin(x))
        return (((p >= low) & (p <= low + s)).all(1)
                & (F > -0.7) & (F < 0.7))
    return (GyroidCube(s, lattice_param=0.4, thresh1=-0.7, thresh2=0.7,
                       center=c, voxel_size=vs),
            Leaf(gyroid, [low] * 3, [low + s] * 3))


def moved(R, part, shape):
    M = np.eye(4)
    kind = R.integers(3)
    if kind == 0:
        v = R.uniform(-2, 2, 3)
        M[:3, 3] = v
        return part.translate(v), Moved(shape, M)
    if kind == 1:
        axis, angle = R.normal(size=3), R.uniform(-180, 180)
        M[:3, :3], _ = part.rotate(axis, angle, return_matrices=True)
        return part.rotate(axis, angle), Moved(shape, M)
    v = R.uniform(0.85, 1.3, 3) * R.choice([-1, 1], 3)
    M[:3, :3] = np.diag(v)
    return part.scale(v), Moved(shape, M)


def a_tree(R, depth, vs, pool):
    if depth == 0:
        pair = pool[R.integers(len(pool))] if pool and R.random() < 0.3 \
            else a_leaf(R, vs)
    else:
        a, sa = a_tree(R, depth - 1, vs, pool)
        b, sb = a_tree(R, R.integers(depth), vs, pool)
        op = '|&^-'[R.integers(4)]
        part = {'|': lambda: a | b, '&': lambda: a & b,
                '^': lambda: a ^ b, '-': lambda: a - b}[op]()
        pair = part, Both(op, sa, sb)
        if R.random() < 0.15:
            pair = ~pair[0], Rest(pair[1])
    if R.random() < 0.2:
        pair[0].render_volume()
    pool.append(pair)
    while R.random() < 0.5:
        pair = moved(R, *pair)
    return pair


@pytest.mark.parametrize('seed', range(150))
def test_the_voxels_are_the_shape_at_their_centers(seed):
    R = np.random.default_rng(seed)
    vs = R.uniform(0.2, 0.3)
    part, shape = a_tree(R, R.integers(1, 4), vs, [])
    grid = part.grid
    part.render_volume()
    assert part.grid is grid, "known before it is rendered"
    V = part._unpack_volume()
    x, y, z = grid.compute_cell_center_ranges()
    P = np.stack(np.meshgrid(x, y, z, indexing='ij'), -1).reshape(-1, 3)
    np.testing.assert_array_equal(V.ravel(), shape.inside(P))
    # Every point of the shape has its voxel
    P = R.uniform(-12, 12, (200000, 3))
    low, high = grid.box()
    here = P[shape.inside(P)]
    assert ((here > low) & (here < high)).all()
    # and there is room around it
    assert V[1:-1, 1:-1, 1:-1].sum() == V.sum()
    if seed % 10 == 0 and ENV.use_cython and V.any():
        for stride in (1, 2):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                mesh = part.render_surface_mesh(mc_stride=stride)
            assert mesh.n_cells == 0 or closure_report(mesh)['watertight']


# --- The grid ---------------------------------------------------------------

def test_a_large_cutter_costs_nothing():
    """Cutting with half of space took the voxels of that half."""
    ball = Sphere(3, voxel_size=0.1)
    half = Cube(100, voxel_size=0.1).translate([0, -50, -50])
    parts = (ball - half, ball & half, half & ball,
             (ball - half).rotate_z(30), (ball | ball) - half)
    for part in parts:
        part.render_volume()
        assert np.prod(part.grid.res_vector.astype(float)) < 1.5 * 80 ** 3
        volume = part._unpack_volume().sum() * np.prod(
            part.grid.voxel_size_vector)
        assert volume == pytest.approx(2 * np.pi * 27 / 3, rel=0.03)


def test_what_is_left_out_does_not_move_a_voxel_or_the_mesh():
    """The grid of the difference is a block of the one around everything."""
    vs = 0.23
    ball, far = Sphere(2.03, voxel_size=vs), Cube(3.1, voxel_size=vs)
    far = far.translate([-9.7, 1.3, 11.9])
    cut, both = ball - far, ball | far
    assert (cut.grid.res_vector < both.grid.res_vector).all()
    for a, b in zip(cut.grid.compute_cell_center_ranges(),
                    both.grid.compute_cell_center_ranges()):
        start = int(np.flatnonzero(b == a[0])[0])
        assert start % 8 == 0
        np.testing.assert_array_equal(a, b[start:start + len(a)])
    # Whole bytes in each row: the voxels added go on at the same distance
    x, _, _ = both.grid.widened().compute_cell_center_ranges()
    assert len(x) % 8 == 0 and 0 < len(x) - both.grid.res_vector[0] < 8
    np.testing.assert_allclose(np.diff(x), both.grid.voxel_size_vector[0])
    if not ENV.use_cython:
        return
    whole = VoxelModel(grid=both.grid, voxel_data=ball.render_on_grid(
        both.grid),
        _voxel_shape=tuple(both.grid.res_vector.astype(int)))
    for stride in (1, 2, 4):
        a, b = (m.render_surface_mesh(mc_stride=stride) for m in (cut, whole))
        assert a.n_cells == b.n_cells
        np.testing.assert_allclose(a.points, b.points, atol=1e-5)


def test_a_part_at_the_end_of_all_grids_is_closed():
    """Nothing is added around the operands: a full array has no room."""
    grid = VoxelGrid((0, 4), (0, 4), (0, 4), voxel_size=0.25)
    full = VoxelModel(grid=grid, voxel_data=np.ones((16, 16, 16), bool))
    part = full - Sphere(1, voxel_size=0.25)
    for stride in (1, 2):
        mesh = part.render_surface_mesh(method='cdt', mc_stride=stride)
        assert closure_report(mesh)['watertight']


def test_many_parts_do_not_each_take_memory(monkeypatch):
    """Every leaf was kept on the grid of the whole part."""
    from voxelcad import voxel_model
    asked = []
    monkeypatch.setattr(voxel_model, '_check_fits',
                        lambda grid, volumes=1: asked.append(volumes))
    row = Sphere(1, voxel_size=0.25)
    for i in range(30):
        row = row | Sphere(1, voxel_size=0.25).translate([2.5 * i, 0, 0])
    plan = row._plan_execution()
    assert len(plan.leaves) == 31 and plan.volumes_at_once() == 3
    row.render_volume()
    assert asked == [3]
    a, b, c, d = (Sphere(r, voxel_size=0.25) for r in (1, 2, 3, 4))
    assert ((a | b) - (c | d))._plan_execution().volumes_at_once() == 4


# --- What is data stays data ------------------------------------------------

def _block_of_data():
    grid = VoxelGrid((0, 4), (0, 4), (0, 4), voxel_size=0.2)
    V = np.zeros((20, 20, 20), bool)
    V[5:15, 5:15, 5:15] = True
    return VoxelModel(grid=grid, voxel_data=V)


def test_scaling_voxels_up_warns_and_scaling_shapes_does_not():
    data = _block_of_data()
    shape = Cube(2, voxel_size=0.2)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        (shape - Sphere(1, voxel_size=0.2)).scale(10)
        shape.translate([1, 0, 0]).scale(10)
        data.scale(1.4)
        data.scale(0.5)
    for part in (data, data.rotate_z(20), data | shape,
                 data.scale(1.4).rotate_z(9)):
        with pytest.warns(UserWarning, match='holds voxels from') as seen:
            part.scale(1.6)
        assert len(seen) == 1 and seen[0].filename == __file__


def test_voxels_put_in_by_hand_are_the_part():
    """Not the operands it was made of before."""
    part = Cube(4, voxel_size=0.2) - Sphere(1, voxel_size=0.2)
    part.render_volume()
    V = part._unpack_volume().copy()
    V[10:] = False
    part.voxel_data = np.packbits(V.ravel(order='F'))
    for made in (part.translate([1, 0, 0]), part | part, part & Cube(9, voxel_size=0.2)):
        made.render_volume()
        assert made._unpack_volume().sum() == V.sum()


def test_a_boolean_of_rendered_parts_still_transforms_as_a_shape():
    """Parts on one grid are combined at once; that made voxels of them."""
    a = Cube(4, center=True, voxel_size=0.2)
    b = GyroidCube(4, center=True, lattice_param=0.4, voxel_size=0.2)
    late = (a - b).scale(3)
    a.render_volume()
    b.render_volume()
    done = a - b
    assert done.voxel_data is not None and type(done) is CSGModel
    done = done.scale(3)
    np.testing.assert_array_equal(done.render_volume(), late.render_volume())


def test_rendered_parts_on_one_grid_are_combined_and_left_as_they_were():
    vs = 0.23
    a = Cube(3, center=True, voxel_size=vs)
    b = GyroidCube(3, center=True, lattice_param=0.4, voxel_size=vs)
    data = [m.render_volume().copy() for m in (a, b)]
    A, B = a._unpack_volume(), b._unpack_volume()
    for x, y, X, Y in ((a, b, A, B), (b, a, B, A)):
        for made, want in ((x | y, X | Y), (x & y, X & Y), (x ^ y, X ^ Y),
                           (x - y, X & ~Y)):
            assert made.voxel_data is not None
            np.testing.assert_array_equal(made._unpack_volume(), want)
        for part in (x - y.translate([0, 0, 0]), (x - y) | x):
            part.render_volume()
    np.testing.assert_array_equal(a.voxel_data, data[0])
    np.testing.assert_array_equal(b.voxel_data, data[1])


# --- ~ ----------------------------------------------------------------------

def test_the_rest_of_the_box_has_no_crust():
    """The voxel of room around a part counted as empty space of its box."""
    def volume(part):
        part.render_volume()
        return part._unpack_volume().sum() * np.prod(
            part.grid.voxel_size_vector)
    assert volume(~Cube(5, voxel_size=0.2)) == 0
    assert volume(~Cube(5, voxel_size=0.2).translate([1, 2, 3])) == 0
    ball = Sphere(3, voxel_size=0.1)
    assert volume(~ball) == pytest.approx(216 - 36 * np.pi, rel=0.01)
    assert volume(~ball.scale(2)) == pytest.approx(
        8 * (216 - 36 * np.pi), rel=0.01)
    assert volume(ball | ~ball) == pytest.approx(216, rel=0.001)
    none = ball & ball.translate([50, 0, 0])
    assert volume(~none) == 0
    # An array has no box but its grid
    assert volume(~_block_of_data()) == pytest.approx(64 - 8)


def test_the_rest_of_a_mesh_has_no_crust():
    pv = pytest.importorskip("pyvista")
    part = ~VoxelModel.from_mesh(pv.Cube(x_length=3, y_length=4, z_length=5),
                                 voxel_size=0.25)
    assert not part._unpack_volume().any()
