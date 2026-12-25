"""exact=True: the mesh lies on the shapes the part was made of, and is as
closed as it was."""
import warnings

import numpy as np
import pytest
import pyvista as pv

import voxelcad.exact_mesh as exact_mesh
import voxelcad.voxel_model as voxel_model
from voxelcad import Cube, Cylinder, GyroidCube, Sphere
from voxelcad._kernels import CYTHON_AVAILABLE
from voxelcad.mesh_cross import crossings
from voxelcad.mesh_repair import closure_report
from voxelcad.shape_tree import Shape, shape_of
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

pytestmark = [
    pytest.mark.skipif(not CYTHON_AVAILABLE, reason="needs the kernel"),
    pytest.mark.filterwarnings("ignore::UserWarning")]

V = 0.5
AXIS, ANGLE = [1, 2, 3], 40
STRIDES = [dict(mc_stride=1), dict(mc_stride=2), dict(mc_stride=3),
           dict(mc_stride=4), dict(mc_stride=2, filter_first=False),
           dict(mc_stride=2, method='cdt')]


def box(*size, **kw):
    return Cube(list(size), voxel_size=V, center=True, **kw)


def rod(h, r, **kw):
    return Cylinder(h, r, voxel_size=V, center=True, **kw)


def ball(r):
    return Sphere(r, voxel_size=V)


def turned(part):
    return part.rotate(AXIS, ANGLE).translate([.3, .1, .2])


def bracket():
    return turned((box(22, 12, 4) | box(4, 12, 22).translate([-9, 0, 9]))
                  - rod(15, 2.5).translate([2, 0, 0])
                  - rod(15, 2.5).translate([8, 0, 0]))


def lattice():
    """A gyroid in a shell, whose upper end stands out by two voxels."""
    sheet = GyroidCube(22, lattice_param=1/8, thresh1=-.6, thresh2=.6,
                       center=True, voxel_size=V)
    return (rod(22, 11) - rod(25, 9.5)) | (rod(20, 10) & sheet)


def exact(part, **kw):
    return part.render_surface_mesh(**{'mc_stride': 2, **kw}, exact=True)


def triangles(mesh):
    return mesh.faces.reshape(-1, 4)[:, 1:]


def corners(mesh):
    return np.asarray(mesh.points, dtype=float)[triangles(mesh)]


def normals(mesh):
    a, b, c = np.moveaxis(corners(mesh), 1, 0)
    n = np.cross(b - a, c - a)
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]


def turns(mesh):
    """Cosine of the angle between the triangles on each edge, and the edges."""
    f = triangles(mesh).astype(np.int64)
    ends = np.sort(np.stack([f, np.roll(f, -1, axis=1)], axis=2), axis=2)
    edges, of = np.unique(ends.reshape(-1, 2), axis=0, return_inverse=True)
    two = np.argsort(of.reshape(-1), kind='stable').reshape(-1, 2) // 3
    n = normals(mesh)
    return np.einsum('ij,ij->i', n[two[:, 0]], n[two[:, 1]]), edges


def bends(mesh, angle=40):
    """How sharply the edges of a part turn from segment to segment, in
    degrees: next to nothing for a clean edge, and much for a saw.  Corners,
    where more than two meet, are left out; so are the ends of an edge."""
    cosine, edges = turns(mesh)
    edges = edges[cosine < np.cos(np.radians(angle))]
    points = np.asarray(mesh.points, dtype=float)
    way = np.vstack([edges, edges[:, ::-1]])
    way = way[np.argsort(way[:, 0], kind='stable')]
    way = way[np.bincount(edges.ravel(), minlength=len(points))[way[:, 0]] == 2]
    out = points[way[:, 1]] - points[way[:, 0]]
    out /= np.linalg.norm(out, axis=1)[:, None]
    return np.degrees(np.arccos(np.clip(
        -np.einsum('ij,ij->i', out[::2], out[1::2]), -1, 1)))


def off(part, mesh, n=3000):
    """How far random places on the mesh are from the shape, by its functions,
    which test_shape_tree holds against the voxels."""
    rng, corner = np.random.default_rng(2), corners(mesh)
    area = np.linalg.norm(np.cross(corner[:, 1] - corner[:, 0],
                                   corner[:, 2] - corner[:, 0]), axis=1)
    pick = rng.choice(len(area), n, p=area / area.sum())
    at = np.einsum('nk,nki->ni', rng.dirichlet([1, 1, 1], n), corner[pick])
    return np.abs(Shape(shape_of(part)).nearest(at, 8.0)[0])


def assert_sound(mesh, step):
    report = closure_report(mesh)
    assert report['watertight'], report
    assert len(crossings(mesh.points, triangles(mesh), step)) == 0


@pytest.mark.parametrize('options', STRIDES, ids=str)
def test_flat_parts_come_out_as_drawn(options):
    """Faces, edges and corners of a turned block with a pocket.  The cutter
    ends flush with the block, and leaves no film there."""
    part = turned(box(12, 12, 8) - box(4, 4, 4).translate([0, 0, 2]))
    mesh = exact(part, **options)
    assert_sound(mesh, 2)
    assert mesh.volume == pytest.approx(12*12*8 - 4*4*4, rel=3e-3)
    # Turned back, every point lies on one of the planes, up to float32
    back = np.asarray(turned(box(1, 1, 1)).M4inv)
    p = np.asarray(mesh.points) @ back[:3, :3].T + back[:3, 3]
    planes = np.abs(np.abs(p)[:, :, None] - [6, 4, 2]).min(axis=(1, 2))
    floor = np.abs(p[:, 2])
    on = np.minimum(planes, floor) < 1e-4
    assert on.mean() > 0.99
    if options == {'mc_stride': 2}:
        assert np.abs(p).max(axis=0) == pytest.approx([6, 6, 4], abs=1e-4)
        assert mesh.volume == pytest.approx(12*12*8 - 4*4*4, rel=1e-4)


def test_round_parts():
    part = turned(rod(22, 9) - rod(30, 6))
    before, mesh = part.render_surface_mesh(mc_stride=2), exact(part)
    assert_sound(mesh, 1)
    back = part.left.M4inv
    p = np.asarray(mesh.points) @ back[:3, :3].T + back[:3, 3]
    r = np.hypot(p[:, 0], p[:, 1])
    side = np.minimum(np.abs(r - 9), np.abs(r - 6)) < 1e-4
    end = np.abs(np.abs(p[:, 2]) - 11) < 1e-4
    assert (side | end).all()
    # The rims are there, all four of them, and the mesh is inside by no more
    # than a chord of a sample's length is
    assert {(round(a), round(b)) for a, b in zip(r[side & end], p[side & end, 2])
            } == {(9, 11), (9, -11), (6, 11), (6, -11)}
    true = np.pi * (81 - 36) * 22
    assert abs(mesh.volume / true - 1) < 0.005 < abs(before.volume / true - 1)


@pytest.mark.parametrize('make', [
    bracket, lattice, lambda: turned(rod(22, 9) - rod(30, 6)),
    lambda: turned(box(20, 15, 12))], ids=['bracket', 'lattice', 'tube', 'box'])
def test_edges_are_lines_and_no_saw(make):
    """A distance can't tell: a saw of half a voxel keeps to the shape."""
    part = make()
    saw, clean = bends(part.render_surface_mesh(mc_stride=2)), bends(exact(part))
    assert np.percentile(saw, 90) > 45
    assert len(clean) > 50
    assert np.percentile(clean, 90) < 20
    assert (clean > 45).mean() < 0.02


HARD = {
    'wall_of_a_voxel': lambda: turned(box(12, 12, .6)),
    'wall_under_a_voxel': lambda: box(12, 12, .4),
    'share_a_face': lambda: box(8, 8, 8) | box(8, 8, 8).translate([8, 0, 0]),
    'share_an_edge': lambda: box(8, 8, 8) | box(8, 8, 8).translate([8, 8, 0]),
    'share_a_corner': lambda: box(8, 8, 8) | box(8, 8, 8).translate([8, 8, 8]),
    'balls_touch': lambda: ball(4) | ball(4).translate([8, 0, 0]),
    'tangent': lambda: box(16, 8, 8) | rod(8, 4).translate([8, 0, 0]),
    'step_under_a_voxel': lambda: box(8, 8, 8) | box(8, 8, 8).translate(
        [4, 0, .1]),
    'four_faces_in_a_point': lambda: (
        box(10, 10, 10)
        & box(20, 20, 20).rotate_x(35).translate([0, 0, -10])
        & box(20, 20, 20).rotate_x(-35).translate([0, 0, -10])
        & box(20, 20, 20).rotate_y(35).translate([0, 0, -10])
        & box(20, 20, 20).rotate_y(-35).translate([0, 0, -10])),
    'exclusive_or': lambda: box(8, 8, 8) ^ ball(5),
    'inverse': lambda: box(12, 12, 12) & ~ball(4),
    'cone_and_ball': lambda: turned(
        Cylinder(15, r1=7, r2=2, center=True, voxel_size=V)
        | ball(5).translate([0, 0, 8])),
    'cone_to_a_tip': lambda: Cylinder(10, r1=4, r2=0, voxel_size=V),
    'wedge': lambda: box(16, 8, 8) - box(40, 20, 10).rotate_y(15).translate(
        [0, 0, 4]),
    'slot_of_a_voxel': lambda: box(12, 12, 8) - box(.5, 8, 20),
    'squashed': lambda: rod(8, 4).scale([1, .4, 1.5]).rotate(AXIS, 50),
    'lattice': lattice,
    'uneven_voxels': lambda: (
        Cube(8, voxel_size=[.3, .5, .9], center=True)
        - Cylinder(10, 2, voxel_size=[.3, .5, .9], center=True)),
}


@pytest.mark.parametrize('stride', [1, 2, 3])
@pytest.mark.parametrize('name', HARD)
def test_hard_places_stay_closed(name, stride):
    part = HARD[name]()
    before = part.render_surface_mesh(mc_stride=stride)
    if before.n_cells == 0:
        assert exact(part, mc_stride=stride).n_cells == 0
        return
    mesh = exact(part, mc_stride=stride)
    assert_sound(mesh, stride * float(part.grid.voxel_size_vector.max()))
    was, now = off(part, before), off(part, mesh)
    assert now.mean() < was.mean()
    assert now.max() < was.max() + 0.1 * stride * V


def drilled(name):
    """A plate with a common hole through it, and the hole as a function of
    x and y, negative inside; the plate is 30 x 20 x 6."""
    plate, half = box(30, 20, 6), .5 * 6
    if name == 'slot':
        cut = (box(12, 6, 10) | rod(10, 3).translate([6, 0, 0])
               | rod(10, 3).translate([-6, 0, 0]))
        return plate - cut, lambda x, y: np.hypot(
            np.maximum(np.abs(x) - 6, 0), y) - half
    if name == 'round_hole':
        return plate - rod(10, 3), lambda x, y: np.hypot(x, y) - half
    long = {'square_slot': 9, 'square_hole': 3}[name]
    return plate - box(2*long, 6, 10), lambda x, y: np.maximum(
        np.abs(x) - long, np.abs(y) - half)


@pytest.mark.parametrize('name', ['slot', 'square_slot', 'square_hole',
                                  'round_hole'])
def test_common_holes_have_no_chips(name):
    """An inner corner, or a round end that runs into a flat side: these had a
    chip of up to a voxel in most places on the grid."""
    part, hole = drilled(name)
    rng = np.random.default_rng(4)
    x, y = rng.uniform(-1, 1, (2, 20000)) * [[14.9], [9.9]]
    top = np.stack([x, y, np.full(len(x), 3.)], axis=1)[hole(x, y) > 0]
    slope = np.stack([hole(x + 1e-5, y) - hole(x, y),
                      hole(x, y + 1e-5) - hole(x, y)]) / 1e-5
    x, y = np.stack([x, y]) - hole(x, y) * slope
    wall = np.stack([x, y, rng.uniform(-3, 3, len(x))], axis=1)[
        np.abs(hole(x, y)) < 1e-4]
    assert len(wall) > 1000
    true = np.vstack([top, wall])
    up = [0, 0, 1]
    for degrees, axis, shift in ((0, up, .1), (1, up, .3), (3, AXIS, .2),
                                 (17, up, .6), (25, AXIS, 0), (52, up, .2),
                                 (80, up, .2)):
        turn, _ = part.rotate(axis, degrees, return_matrices=True)
        mesh = exact(part.rotate(axis, degrees).translate([shift, 0, shift]))
        assert_sound(mesh, 1)
        away = pv.PolyData(true @ turn.T + [shift, 0, shift]
                           ).compute_implicit_distance(mesh)
        assert np.abs(away['implicit_distance']).max() < .25 * V


@pytest.mark.parametrize('stride', [1, 2])
def test_a_flat_cone_keeps_its_rim(stride):
    """Smoothing takes two to three voxels off an edge of 20 degrees."""
    part = Cylinder(3, r1=8, r2=0, voxel_size=V)
    rim = [np.hypot(*np.asarray(mesh.points).T[:2]).max() for mesh in (
        part.render_surface_mesh(mc_stride=stride), exact(part, mc_stride=stride))]
    assert rim[0] < 7.2
    assert rim[1] == pytest.approx(8, abs=1e-4)


def test_a_new_patch_that_crosses_is_noticed():
    """Triangles that did not move are not looked at, for the mesh from the
    voxels does not cross itself; one that was put in can."""
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [.4, .4, 1],
                       [.4, .4, -1], [3, 3, 0.]])
    surfaces, _ = surfaces_at(box(8, 8, 8), [1, 1, 4])
    net = exact_mesh._Net(surfaces, points, np.array([[0, 1, 2], [3, 4, 5]]))
    net.place, net.back = points.copy(), np.ones(6, dtype=bool)
    net.surface, net.calm = np.full(2, -1), np.zeros(2, dtype=bool)
    assert len(net.crossed()) == 0
    net.joined = np.array([True, False])
    assert net.crossed().tolist() == [0, 1]
    # And said, so that all is done again without a patch there
    assert len(net.give_back(np.empty(0, dtype=int))) == 2


def test_done_again_without_patches_where_one_got_stuck(monkeypatch):
    real, kept, joining = exact_mesh._Net.give_back, [], []

    def stuck(self, bad):
        real(self, bad)
        return np.array([[1., len(joining), 3]]) if len(joining) < 7 else []

    def finish(self, real=exact_mesh._Net.finish):
        if len(self.keep) > len(kept):
            kept.append(self.keep)
            joining.append(self.joining)
        return real(self)

    monkeypatch.setattr(exact_mesh._Net, 'give_back', stuck)
    monkeypatch.setattr(exact_mesh._Net, 'finish', finish)
    assert closure_report(exact(drilled('round_hole')[0]))['watertight']
    assert [len(keep) for keep in kept[:3]] == [1, 2, 3]
    assert joining[:5] == 5 * [True] and joining[-1] is False


@pytest.mark.parametrize('sides, filled', [
    ([[1, 0, 4], [2, 1, 4], [3, 2, 4], [0, 3, 4]], True),
    # Here the edge that would mend it is in use on the other side
    ([[1, 0, 3], [2, 1, 3]], False)])
def test_a_folded_patch_is_filled_anew(sides, filled):
    """Four points of a box's top, with an inner corner at the last one, joined
    across that corner: one of the two triangles lies upside down."""
    points = np.array([[0, 0, 4], [2, 1, 4], [0, 2, 4], [1, 1, 4], [1, 1, 2.]])
    faces = np.array([[0, 1, 2], [0, 2, 3]] + sides)
    surfaces, (top,) = surfaces_at(box(8, 8, 8), [1, 1, 4])
    net = exact_mesh._Net(surfaces, points, faces)
    net.surface = np.array([top, top] + len(sides) * [-1])
    net.place, net.back = points.copy(), np.zeros(5, dtype=bool)
    left = net._refill(np.array([1]))
    ends = np.sort(net.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    assert (np.unique(ends, axis=0, return_counts=True)[1] == 2).all()
    assert len(left) == (0 if filled else 1)
    assert ([1, 3] in ends[:].tolist()) and len(net.faces) == len(faces)
    if filled:
        flat = net.faces[net.surface == top]
        corner = points[flat]
        up = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        assert (up[:, 2] > 0).all() and len(flat) == 2


def two_folded_patches():
    """The patch above twice, on planes that meet in the line through points 1
    and 3, each on a pyramid of its own.  Both are mended by an edge there."""
    turn = np.radians(30)
    y, z = np.array([0, np.cos(turn), np.sin(turn)]), np.array(
        [0, -np.sin(turn), np.cos(turn)])
    points = np.array([[0, 0, 4], [2, 1, 4], [0, 2, 4], [1, 1, 4], [1, 1, 2],
                       [0, 1, 4] - y, [0, 1, 4] + y, [1, 1, 4] - 2*z])
    first = np.array([[0, 1, 2], [0, 2, 3], [1, 0, 4], [2, 1, 4], [3, 2, 4],
                      [0, 3, 4]])
    faces = np.vstack([first, np.array([5, 1, 6, 3, 7])[first]])
    part = box(8, 8, 8) | box(8, 8, 8).translate([0, -1, -4]).rotate_x(
        30).translate([0, 1, 4])
    surfaces, (top, other) = surfaces_at(part, [1, -1, 4], [0, 1, 4] + 2*y)
    net = exact_mesh._Net(surfaces, points, faces)
    net.surface = np.full(12, -1)
    net.surface[[0, 1]], net.surface[[6, 7]] = top, other
    net.place, net.back = points.copy(), np.zeros(8, dtype=bool)
    net._farther = lambda new, old: False   # half of each is in the other box
    return net


def test_two_patches_draw_no_edge_twice():
    """Four triangles met there.  Found by RT, on ribs that cross."""
    net = two_folded_patches()
    left = net._refill(np.array([1, 7]))
    ends = np.sort(net.faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    assert ends.tolist().count([1, 3]) == 2 and len(left) == 1
    assert (np.unique(ends, axis=0, return_counts=True)[1] == 2).all()
    assert len(net._shared_edges()) == 0


def test_an_edge_that_two_patches_share_is_seen():
    net = two_folded_patches()
    net.faces[[0, 1, 6, 7]] = [[0, 1, 3], [1, 2, 3], [5, 1, 3], [1, 6, 3]]
    assert len(net._shared_edges()) == 0            # as the voxels had it
    net.joined = np.isin(np.arange(12), [6, 7])
    assert net._shared_edges().tolist() == [1, 3]


def test_ears():
    square = np.array([[0, 0], [1, 0], [2, 0], [2, 2], [0, 2.]])
    notch = np.array([[0, 0], [3, 0], [3, 3], [2, 1], [0, 3.]])
    for rim in (square, notch):
        filled = exact_mesh._ears(rim, set())
        assert len(filled) == 3
        a, b, c = np.moveaxis(rim[np.array(filled)], 1, 0)
        (ux, uy), (vx, vy) = (b - a).T, (c - a).T
        area = (ux * vy - uy * vx) / 2
        x, y = rim.T
        assert area.min() > 0
        assert area.sum() == pytest.approx(
            (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() / 2)
    assert exact_mesh._ears(notch[::-1], set()) is None
    assert exact_mesh._ears(np.array([[0, 0], [2, 2], [2, 0], [0, 2.]]),
                            set()) is None
    # The one cut that a kite with an inner corner allows is there already
    dart = np.array([[0, 0], [2, 1], [0, 2], [1, 1.]])
    assert exact_mesh._ears(dart, set()) is not None
    assert exact_mesh._ears(dart, {(1, 3), (3, 1)}) is None


def test_few_points_go_back():
    """Where the lattice is as fine as the samples, only the places themselves
    keep the mesh of the voxels: 81 of 4162 points, and 267 before that."""
    part = lattice()
    mesh = exact(part, mc_stride=3)
    value, _ = Shape(shape_of(part)).nearest(np.asarray(mesh.points, float), 1.)
    assert (np.abs(value) > .02).sum() < .04 * mesh.n_points


def random_part(rng):
    def shape():
        a, b, c = rng.uniform(2, 13, 3)
        kind = rng.integers(5)
        part = (box(a, b, c) if kind < 2 else ball(a / 2) if kind == 2
                else rod(a, b / 2) if kind == 3
                else Cylinder(a, r1=b/2, r2=c/4, voxel_size=V, center=True))
        if rng.random() < .5:
            part = part.rotate(rng.normal(size=3), rng.uniform(0, 180))
        shift = rng.uniform(-4, 4, 3)
        return part.translate(np.round(shift) if rng.random() < .4 else shift)
    part = shape()
    for _ in range(rng.integers(1, 5)):
        other = shape()
        part = [part | other, part - other, part & other,
                part ^ other][rng.choice(4, p=[.45, .4, .1, .05])]
    return part


@pytest.mark.parametrize('seed', range(16))
def test_random_parts(seed):
    rng = np.random.default_rng([3, seed])
    part, stride = random_part(rng), int(rng.integers(1, 4))
    before = part.render_surface_mesh(mc_stride=stride)
    mesh = exact(part, mc_stride=stride)
    if before.n_cells:
        assert_sound(mesh, stride * V)
        assert off(part, mesh).mean() < off(part, before).mean()


@pytest.mark.parametrize('share', [.02, .3, 1])
def test_closed_whatever_goes_wrong(share, monkeypatch):
    """Points sent to a wrong place, off by up to two samples, and called good:
    the mesh may be no better then, but not open, folded or crossed."""
    real, rng = exact_mesh._Surfaces.try_on, np.random.default_rng(5)

    def wrong(self, points, surfaces, base, normal=None):
        moved, good = real(self, points, surfaces, base, normal)
        some = rng.random(len(moved)) < share
        moved[some] += rng.uniform(-2, 2, (some.sum(), 3)) * self.step
        return moved, good | some

    monkeypatch.setattr(exact_mesh._Surfaces, 'try_on', wrong)
    part = turned(drilled('slot')[0])
    mesh = exact(part)
    assert_sound(mesh, 1)
    assert turns(mesh)[0].min() > -0.999        # none lies on its neighbor
    assert mesh.volume == pytest.approx(
        part.render_surface_mesh(mc_stride=2).volume, rel=.1)


def test_a_surface_inside_the_part_is_none():
    """Where two solids share a face, and where a cutter ends flush with one,
    the functions are zero, but the part does not end."""
    seam = box(8, 8, 8) | box(8, 8, 8).translate([8, 0, 0])
    pocket = box(12, 12, 8) - box(4, 4, 4).translate([0, 0, 2])
    for part, inner, outer in ((seam, [4, 1, 1], [12, 1, 1]),
                               (pocket, [1, 1, 4], [5, 1, 4])):
        shape = Shape(shape_of(part))
        surfaces = exact_mesh._Surfaces(shape, np.full(3, 1.0))
        for place, ends in ((inner, False), (outer, True)):
            point = np.array([place], float)
            value, surface = shape.nearest(point, 1.0)
            assert abs(value[0]) < 1e-9
            assert surfaces.try_on(point, surface[:, None], point)[1] == ends


def surfaces_at(part, *places):
    """The part's surfaces, and the number of the one that ends it at each of
    these places."""
    surfaces = exact_mesh._Surfaces(Shape(shape_of(part)), np.full(3, 1.0))
    return surfaces, surfaces.shape.nearest(np.array(places, float), 2.0)[1]


def test_an_edge_ends_at_its_corner():
    """Past the corner of a hole the wall's plane runs on under the plate's
    top: a point there lies on both planes, and still on no edge."""
    surfaces, pair = surfaces_at(drilled('square_hole')[0],
                                 [3, 1, 1], [5, 5, 3])
    along = np.array([[3, 1, 3.], [3, 2.9, 3], [3, 3.1, 3], [3, 5, 3]])
    _, good = surfaces.try_on(along, np.tile(pair, (4, 1)), along)
    assert good.tolist() == [True, True, False, False]


def test_a_round_end_runs_on_into_the_flat_side():
    surfaces, (flat, end, top) = surfaces_at(
        drilled('slot')[0], [2, 3, 1], [9, 0, 1], [0, 8, 3])
    at = np.array([[5.8, 3, 1.]] * 3)
    assert surfaces.run_on(at, np.array([flat, end, flat]),
                           np.array([end, flat, top])).tolist() == [
                               True, True, False]
    # There is no place where they make an edge either
    _, good = surfaces.try_on(at, np.tile([flat, end], (3, 1)), at)
    assert not good.any()


def test_two_planes_in_one_place_make_no_corner():
    part = box(8, 8, 8) | box(4, 12, 8)     # their tops are one plane
    surfaces, (side,) = surfaces_at(part, [4, 1, 1])
    tops = [k for k in range(12) if abs(surfaces.shape.on(
        np.array([[1, 1, 4.]]), np.array([k]))[0][0]) < 1e-9]
    assert len(tops) == 2
    point = np.array([[4, 1, 4.]])
    assert surfaces.try_on(point, np.array([[side, tops[0]]]), point)[1]
    assert not surfaces.try_on(point, np.array([[side, *tops]]), point)[1]


def test_the_far_side_of_a_wall_is_not_taken():
    """The nearest surface can be the other side of a thin wall: the way the
    mesh faces tells them apart."""
    surfaces = exact_mesh._Surfaces(Shape(shape_of(box(12, 12, .4))),
                                    np.full(3, V))
    point, up = np.array([[1, 1, -.05]]), np.array([[.1, 0, 1]])
    for way in (up, -up):
        place, labels = surfaces.nearest(point, way, point)
        assert place[0, 2] == pytest.approx(.2 * np.sign(way[0, 2]))
        assert (labels[0] >= 0).sum() == 1


def test_a_triangle_across_a_corner_is_cut():
    """Each of its points lies on an edge of the box, so no edge of the triangle
    needs a cut, and yet it cuts the corner off."""
    points = np.array([[4, 4, 3], [3, 4, 4], [4, 3, 4], [3, 3, 3.]])
    faces = np.array([[0, 1, 2], [0, 3, 1], [1, 3, 2], [2, 3, 0]])
    net = exact_mesh._Net(exact_mesh._Surfaces(
        Shape(shape_of(box(8, 8, 8))), np.full(3, 1.0)), points, faces)
    net.labels = np.array([[0, 1, -1], [1, 2, -1], [0, 2, -1], [-1, -1, -1]])
    net.place = points.copy()
    assert net.cut()
    np.testing.assert_allclose(net.place[4:], [[4, 4, 4]], atol=1e-6)
    assert len(net.faces) == 6


def test_solids_that_ran_into_each_other_are_parted():
    """Neither has a fold or an edge near the place, so only a look at the
    whole mesh finds it."""
    part = ball(4) | ball(4).translate([8.6, 0, 0])
    mesh = part.render_surface_mesh(mc_stride=2)
    net = exact_mesh._Net(exact_mesh._Surfaces(
        Shape(shape_of(part)), np.full(3, 2*V)), mesh.points, triangles(mesh))
    net.settle()
    net.place[net.place[:, 0] > 4.3] -= [1.2, 0, 0]
    assert len(crossings(net.place, net.faces, 1.)) > 5
    net.give_back(np.empty(0, dtype=int))
    assert len(crossings(net.place, net.faces, 1.)) == 0
    assert .01 < net.back.mean() < .5


def test_the_part_that_is_cut_fits_back_in():
    """Its border is shared with triangles that nobody cuts: a point that moved
    or an edge that was cut there would tear the mesh."""
    part = turned(box(20, 15, 12))
    mesh = part.render_surface_mesh(mc_stride=1)
    net = exact_mesh._Net(exact_mesh._Surfaces(
        Shape(shape_of(part)), np.full(3, V)), mesh.points, triangles(mesh))
    piece, inside = net.part(net.busy())
    assert 0 < inside.sum() < len(inside)
    border = np.intersect1d(net.faces[inside], net.faces[~inside])
    np.testing.assert_array_equal(np.sort(piece.points[piece.held]), border)
    every = np.arange(len(piece.faces))
    before = piece.place.copy()
    piece.settle()
    moved = piece.slide(every)
    assert len(moved) > 100 and not piece.held[moved].any()
    np.testing.assert_array_equal(piece.place[piece.held], before[piece.held])


def test_no_point_moves_far():
    for make in (bracket, lattice, HARD['exclusive_or'], HARD['wedge']):
        part = make()
        before = part.render_surface_mesh(mc_stride=2)
        net = exact_mesh._moved(before.points, triangles(before),
                                shape_of(part), np.full(3, 2*V))
        moved = np.linalg.norm(net.place - net.base, axis=1)
        # Two diagonals of a cell of samples for an edge, and one for a face
        assert .3 < moved.max() < 2 * np.sqrt(3) * 2 * V
        face = net.labels[:, 1] < 0
        assert moved[face].max() < np.sqrt(3) * 2 * V


def test_the_sides_of_a_thin_wall_stay_apart():
    mesh = exact(box(12, 12, .6), mc_stride=1)
    z, n = corners(mesh).mean(axis=1)[:, 2], normals(mesh)[:, 2]
    flat = np.abs(n) > .5
    assert flat.sum() > 1000
    np.testing.assert_allclose(z[flat], .3 * np.sign(n[flat]), atol=1e-5)


def test_what_is_only_voxels_stays():
    """Half of the part is an array: that keeps its mesh, the rest is exact."""
    grid = VoxelGrid((-5, 0), (-3, 3), (-3, 3), V)
    filled = np.zeros(grid.res_vector.astype(int), bool)
    filled[2:, 2:-2, 2:-2] = True
    array = VoxelModel(grid=grid, voxel_data=filled)
    part = array | box(6, 4, 4).translate([3, 0, 0]).rotate_x(20)
    before, mesh = part.render_surface_mesh(mc_stride=1), exact(part, mc_stride=1)
    assert_sound(mesh, V)
    p, q = np.asarray(before.points), np.asarray(mesh.points)
    kept = p[p[:, 0] < -1.5]
    assert len(kept) > 100
    there = {tuple(x) for x in q.tolist()}
    assert all(tuple(x) in there for x in kept.tolist())
    end = q[q[:, 0] > 5]
    assert np.ptp(end[np.abs(end[:, 0] - 6) < .1, 0]) < 1e-5


def test_refuses_what_it_cannot_do(tmp_path):
    array = VoxelModel(grid=VoxelGrid((0, 4), (0, 4), (0, 4), V),
                       voxel_data=np.ones((8, 8, 8), bool))
    by_hand = box(4, 4, 4)
    by_hand.render_volume()
    by_hand.voxel_data = by_hand.voxel_data.copy()
    imported = VoxelModel.from_mesh(pv.Sphere(radius=3), voxel_size=V)
    for part in (array, by_hand, imported, array | by_hand):
        for name in ('part.stl', 'part.3mf'):
            with pytest.raises(ValueError, match='only voxels'):
                part.export(str(tmp_path / name), exact=True)
    with pytest.raises(ValueError, match='isovalue'):
        box(4, 4, 4).export(str(tmp_path / 'a.stl'), exact=True, isovalue=.5)
    assert not list(tmp_path.iterdir())
    given = box(4, 4, 4)
    given.pv_surf = pv.Sphere()
    with pytest.raises(ValueError, match='cache=False'):
        exact(given)
    assert exact(given, cache=False).volume == pytest.approx(64, rel=1e-5)


def test_goes_with_the_other_options(tmp_path):
    part = turned(box(12, 8, 6)) | box(2, 2, 2).translate([20, 0, 0])
    both = 12*8*6 + 8
    rough = part.render_surface_mesh(mc_stride=2)
    mesh = exact(part)
    assert mesh.volume == pytest.approx(both, rel=1e-4)
    assert np.array_equal(exact(part).points, mesh.points)  # from the cache
    assert part.render_surface_mesh(mc_stride=2).volume == rough.volume
    assert exact(part, only_largest_component=True).volume == pytest.approx(
        both - 8, rel=1e-4)
    few = exact(part, target_reduction=.95)
    assert few.n_cells <= .06 * mesh.n_cells
    assert few.volume == pytest.approx(both, rel=1e-4)
    for name in ('part.stl', 'part.3mf'):
        part.export(str(tmp_path / name), exact=True)
        read = (voxel_model.read_3mf if name.endswith('3mf') else pv.read)(
            str(tmp_path / name))
        assert closure_report(read)['watertight']
        assert read.volume == pytest.approx(both, rel=1e-4)


@pytest.mark.parametrize('shift', [[1e3, -2e3, 500], [1e5, 0, 0]])
def test_far_from_the_origin(shift):
    mesh = exact(turned(box(8, 8, 8) - rod(12, 2)).translate(shift))
    assert closure_report(mesh)['watertight']
    assert mesh.translate(-np.array(shift), inplace=False).volume == \
        pytest.approx(512 - np.pi*4*8, rel=.01)


def test_warnings_are_those_of_the_voxels():
    """What the voxels lost, exact=True does not bring back, and says so."""
    part = box(20, 20, 8) | box(20, .6, 6).translate([0, 0, 7])
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter('always')
        part.render_surface_mesh(mc_stride=4)
        plain = [str(w.message) for w in said]
        said.clear()
        exact(part, mc_stride=4)
        assert [str(w.message) for w in said] == plain


def test_crossings():
    def tent(x, z):
        return [[x, 0, z], [x + 1, 0, z], [x + .4, 1, z], [x + .4, .3, z + 1]]
    solid = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]])
    faces = np.vstack([solid, solid + 4])

    def pairs(x, z):
        return crossings(np.array(tent(0, 0) + tent(x, z), float), faces, 1.)
    assert len(pairs(.2, .3))
    assert len(pairs(5, 0)) == 0
    assert len(pairs(1, 0)) == 0        # they touch in a point
    assert len(pairs(0, 1)) == 0
    assert len(pairs(0, 0)) == 0        # the same solid twice lies on itself
    # A triangle that goes through a neighbor it shares a point with
    points = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [1, 1, 1],
                       [.4, .4, -1], [1, -3, -1]])
    for last, count in ((4, 1), (5, 0)):    # below it, or past its far side
        assert len(crossings(points, np.array([[0, 1, 2], [0, 3, last]]),
                             1.)) == count
