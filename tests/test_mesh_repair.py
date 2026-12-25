"""closure_report, and closed meshes under a budget (mesh_repair)."""
import builtins
import warnings

import numpy as np
import pytest

import voxelcad.mesh_repair as mr
from voxelcad import Cube, Cylinder, GyroidCube, Sphere, _kernels

pv = pytest.importorskip("pyvista")


def polydata(points, faces):
    faces = np.asarray(faces)
    return pv.PolyData(np.asarray(points, dtype='float32'), np.column_stack(
        [np.full(len(faces), 3), faces]))


def soup(mesh):
    """The mesh as an STL file holds it: three points per triangle."""
    points = mesh.points[mesh.faces.reshape(-1, 4)[:, 1:]].reshape(-1, 3)
    return polydata(points, np.arange(len(points)).reshape(-1, 3))


TETRA = ([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
         [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])


@pytest.fixture(scope='module')
def lattice():
    """Walls of about 1.6 mm that decimate well."""
    return GyroidCube(10, lattice_param=0.3, thresh1=-0.5, thresh2=0.5,
                      voxel_size=0.2)


# --- decimate ---

class Stub(pv.PolyData):
    """A mesh that decimates to the one given."""
    result = None

    def decimate(self, reduction):
        return self.result


def decimated_to(mesh):
    stub = Stub(mesh)
    stub.result = mesh
    return mr._decimate_vtk(stub, 0.5)


def with_faces(mesh, faces):
    return polydata(mesh.points, faces)


def test_one_loose_triangle_goes_and_the_rest_stays(sphere32):
    good = sphere32.render_surface_mesh().decimate(0.9)
    faces = good.faces.reshape(-1, 4)[:, 1:]
    a, b, _ = faces[7]
    far = next(p for p in range(good.n_points)
               if not (faces[(faces == a).any(1) | (faces == b).any(1)]
                       == p).any())
    torn = with_faces(good, np.vstack([faces[:3], [[a, b, far]], faces[3:]]))
    assert mr.closure_report(torn)['open_edges'] == 2
    assert mr.closure_report(torn)['nonmanifold_edges'] == 1
    done = decimated_to(torn)
    assert mr.closure_report(done)['watertight']
    assert done.n_cells == good.n_cells
    assert done.volume == pytest.approx(good.volume, rel=1e-6)


def test_a_missing_triangle_is_put_back_the_right_way_round(sphere32):
    good = sphere32.render_surface_mesh().decimate(0.9)
    faces = good.faces.reshape(-1, 4)[:, 1:]
    done = decimated_to(with_faces(good, np.delete(faces, [4, 200], axis=0)))
    assert mr.closure_report(done)['watertight']
    assert done.n_cells == good.n_cells
    assert done.volume == pytest.approx(good.volume, rel=1e-6)


def test_a_triangle_on_its_own_is_not_made_into_two(sphere32):
    good = sphere32.render_surface_mesh().decimate(0.9)
    faces = good.faces.reshape(-1, 4)[:, 1:]
    points = np.vstack([good.points, [[9, 9, 9], [9, 9, 8], [9, 8, 9]]])
    n = good.n_points
    done = decimated_to(polydata(
        points, np.vstack([faces, [[n, n + 1, n + 2]]])))
    assert mr.closure_report(done)['watertight']
    assert done.n_cells == good.n_cells


def test_a_larger_hole_is_left_and_counted(sphere32):
    torn = holed(sphere32.render_surface_mesh().decimate(0.9))
    assert decimated_to(torn) is torn
    assert mr.closure_report(torn)['open_edges'] > 3


def test_a_mesh_that_came_out_closed_is_returned_as_it_is(sphere32):
    good = sphere32.render_surface_mesh().decimate(0.9)
    assert decimated_to(good) is good


@pytest.mark.parametrize('way', ['kernel', 'vtk'])
def test_target_reduction_leaves_the_surface_closed(way, request):
    """VTK's decimation opens this one."""
    request.getfixturevalue(way)
    part = GyroidCube(8, lattice_param=0.3, thresh1=-0.3, thresh2=0.3,
                      voxel_size=0.25)
    full = part.render_surface_mesh()
    assert not mr.closure_report(full.decimate(0.9))['watertight']
    for cache in (True, False):
        mesh = part.render_surface_mesh(cache=cache,
                                        target_reduction=0.9)
        assert mr.closure_report(mesh)['watertight']


@pytest.fixture
def kernel():
    if _kernels.collapse_edges is None:
        pytest.skip("kernels not compiled")


def topology(mesh):
    """(pieces and cavities, holes through them), of a closed mesh."""
    report = mr.closure_report(mesh)
    assert report['watertight']
    pieces = mr.n_pieces(mesh)
    return pieces, pieces - (report['n_points'] - report['n_faces'] // 2) / 2


def one_way(mesh):
    """Whether the two triangles on each edge run it in opposite directions."""
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    runs = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    there = {(a, b) for a, b in runs.tolist()}
    return len(there) == len(runs) and all((b, a) in there for a, b in there)


def n_crossing(mesh):
    """Pairs of triangles through each other: all pairs, in whole numbers."""
    points = np.rint(np.asarray(mesh.points, float) * 2**20).astype(object)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    corners = np.asarray(mesh.points)[faces]
    low, high = corners.min(axis=1), corners.max(axis=1)

    def side(a, b, c, d):
        u, v, w = b - a, c - a, d - a
        volume = (u[0] * (v[1] * w[2] - v[2] * w[1])
                  - u[1] * (v[0] * w[2] - v[2] * w[0])
                  + u[2] * (v[0] * w[1] - v[1] * w[0]))
        return (volume > 1e-4 * 8**20) - (volume < -1e-4 * 8**20)

    def pierces(one, other):
        a, b, c = points[faces[other]]
        for i, j in faces[one][[[0, 1], [1, 2], [2, 0]]]:
            if i in faces[other] or j in faces[other]:
                continue
            p, q = points[i], points[j]
            if side(a, b, c, p) * side(a, b, c, q) < 0 and abs(
                    side(p, q, a, b) + side(p, q, b, c) + side(p, q, c, a)) == 3:
                return True
        return False

    return sum(
        pierces(i, j) or pierces(j, i) for i in range(len(faces))
        for j in i + 1 + np.flatnonzero(((low[i] <= high[i + 1:])
                                         & (low[i + 1:] <= high[i])).all(axis=1)))


def crossed_boxes():
    """Two pieces that touch along lines.  Found by RT."""
    a = Cube([24, 20, 14], center=True, voxel_size=1.0)
    return a ^ a.rotate([0, 0, 1], 20).translate([5, 3, 2])


def box_and_rod():
    return Cube([24, 20, 14], center=True, voxel_size=1.0) ^ Cylinder(
        20, r=6, center=True, voxel_size=1.0).rotate_x(20).translate([5, 3, 2])


@pytest.mark.parametrize('part, options', [
    (crossed_boxes, dict(exact=True)), (box_and_rod, {})])
def test_a_reduced_mesh_does_not_cross_itself(kernel, monkeypatch, part,
                                              options):
    part, shares = part(), (0.9, 0.94, 0.95)
    for share in shares:
        small = part.render_surface_mesh(
            mc_stride=2, target_reduction=share, **options)
        assert n_crossing(small) == 0
        topology(small)
    # Without looking for crossings there are some, or this shows nothing. At
    # which reduction depends on the last digits, and so on the machine
    monkeypatch.setattr(mr, 'AGAIN', 1)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter('always')
        crossed = [n_crossing(part.render_surface_mesh(
            mc_stride=2, target_reduction=share, **options))
            for share in shares]
    assert max(crossed) > 0
    assert any('pass through each other' in str(w.message) for w in said)


def test_held_points_stay_and_the_rest_goes(kernel, sphere32):
    mesh = sphere32.render_surface_mesh()
    points, faces = np.asarray(mesh.points), mesh.faces.reshape(-1, 4)[:, 1:]
    held = points[:, 2] > 0
    kept, few = _kernels.collapse_edges(points, faces, 1000, held=held)
    top = points[held]
    near = np.abs(kept[:, None] - top[::97]).sum(axis=2).min(axis=0)
    assert near.max() < 1e-5 and len(few) < len(faces)
    assert (kept[:, 2] > 1e-5).sum() >= held.sum()
    with pytest.raises(ValueError, match='held'):
        _kernels.collapse_edges(points, faces, 1000, held=held[:-1])


@pytest.mark.parametrize('stride', [1, 2])
@pytest.mark.parametrize('seed', range(6))
def test_the_kernel_keeps_closed_what_vtk_opens(kernel, seed, stride):
    """Coarse gyroids on a solid base, where walls are hardly a sample thick."""
    rng = np.random.default_rng(seed)
    band, lattice = rng.uniform(0.25, 0.8), rng.uniform(0.2, 0.5)
    vs = [0.2, (0.15, 0.15, 0.3)][seed % 2]
    part = (Cylinder(h=6, r=4, center=True, voxel_size=vs)
            & GyroidCube([8, 8, 6], lattice_param=[lattice] * 3, thresh1=-band,
                         thresh2=band, center=True, voxel_size=vs)
            ) | Cylinder(h=1, r=4, center=True, voxel_size=vs).translate(
                [0, 0, -3])
    full = part.render_surface_mesh(mc_stride=stride)
    want = topology(full)
    for reduction in (0.3, 0.75, 0.9, 0.97):
        small = mr.decimate(full, reduction)
        assert topology(small) == want and one_way(small)
        if reduction < 0.95:
            assert small.n_cells <= round(full.n_cells * (1 - reduction))
        if reduction < 0.5:
            assert small.volume == pytest.approx(full.volume, rel=0.02)


def test_the_kernel_is_as_close_as_vtk(kernel):
    full = Sphere(r=4, voxel_size=0.2).render_surface_mesh()

    def off(mesh):
        return np.sqrt(np.mean((np.linalg.norm(mesh.points, axis=1) - 4)**2))
    for reduction in (0.5, 0.9):
        ours, theirs = mr.decimate(full, reduction), full.decimate(reduction)
        assert abs(ours.n_cells - theirs.n_cells) <= 2
        assert off(ours) < 1.1 * off(theirs)
        assert ours.volume == pytest.approx(full.volume, rel=2e-3)


def test_pieces_cavities_and_holes_survive_any_reduction(kernel):
    part = Sphere(r=5, voxel_size=0.25) - Sphere(r=2, voxel_size=0.25)
    part = part - Cylinder(h=12, r=0.8, center=True, voxel_size=0.25).translate(
        [3.5, 0, 0])
    for x in (6, 7.2):
        part = part | Sphere(r=0.5, voxel_size=0.25).translate([x, 0, 0])
    full = part.render_surface_mesh(mc_stride=1)
    assert topology(full) == (4, 1)
    least = mr.decimate(full, 0.9999)
    assert topology(least) == (4, 1) and least.n_cells < 100


def test_the_mesh_given_is_left_alone_and_its_precision_kept(kernel, sphere32):
    full = sphere32.render_surface_mesh()
    before = full.copy()
    assert mr.decimate(full, 0.5).points.dtype == full.points.dtype
    assert full == before
    same = mr.decimate(full, 0)
    assert same.n_cells == full.n_cells


def test_far_from_the_origin_nothing_opens(kernel):
    at = np.array([3000.0, -2000.0, 1000.0])
    full = GyroidCube(6, lattice_param=0.3, thresh1=-0.5, thresh2=0.5,
                      voxel_size=0.2).render_surface_mesh()
    small = mr.decimate(full.translate(at, inplace=False), 0.8)
    assert mr.closure_report(small)['watertight']
    assert small.center == pytest.approx(at + full.center, abs=0.05)


def test_a_closed_mesh_far_away_is_not_welded_shut(kernel):
    """3 m out a float32 is good to 0.25 micrometres, 100 m out to 8."""
    full = GyroidCube(6, lattice_param=0.3, thresh1=-0.5, thresh2=0.5,
                      voxel_size=0.2).render_surface_mesh()
    small = mr.decimate(full, 0.5)
    for far in (3e3, 1e5):
        moved = small.translate([far, 0, 0], inplace=False)
        moved.points = moved.points.astype('float64')
        assert mr.closure_report(moved)['watertight']
        assert mr.closure_report(moved)['n_points'] == small.n_points
        less = mr.decimate(moved, 0.5)
        assert mr.closure_report(less)['watertight']


@pytest.mark.parametrize('reduction', [1, 1.0, 75, -0.1, float('nan')])
def test_a_share_that_is_none_is_refused(sphere32, reduction):
    with pytest.raises(ValueError, match='from 0 to less than 1'):
        mr.decimate(sphere32.render_surface_mesh(), reduction)


def test_an_open_mesh_goes_to_vtk(kernel, sphere32, monkeypatch):
    asked = []
    monkeypatch.setattr(mr, '_decimate_vtk',
                        lambda mesh, share: asked.append(share))
    mr.decimate(holed(sphere32.render_surface_mesh()), 0.5)
    assert asked == [0.5]


def test_no_triangle_turns_over(kernel):
    """On a flat face a fold costs nothing, so the error doesn't prevent it."""
    cube = Cube(6, center=True, voxel_size=0.15).render_surface_mesh()
    for reduction in (0.9, 0.99):
        small = mr.decimate(cube, reduction)
        corners = small.points[small.faces.reshape(-1, 4)[:, 1:]].astype(float)
        normal = np.cross(corners[:, 1] - corners[:, 0],
                          corners[:, 2] - corners[:, 0])
        middle = corners.mean(axis=1)
        flat = np.abs(middle).max(axis=1) > 2.98
        axis = np.abs(middle).argmax(axis=1)
        rows = np.arange(len(normal))
        out = normal[rows, axis] * np.sign(middle[rows, axis])
        assert flat.sum() > 20 and (out[flat] > 0).all()
        assert small.area == pytest.approx(cube.area, rel=0.01)


def test_few_triangles_turn_over_on_a_round_part(kernel):
    """Without the check for it, 12 do."""
    full = Sphere(r=4, voxel_size=0.15).render_surface_mesh()
    small = mr.decimate(full, 0.5)
    corners = small.points[small.faces.reshape(-1, 4)[:, 1:]].astype(float)
    normal = np.cross(corners[:, 1] - corners[:, 0],
                      corners[:, 2] - corners[:, 0])
    assert (np.einsum('ij,ij->i', normal, corners.mean(axis=1)) > 0).all()


def test_a_mesh_too_large_for_the_numbers_is_refused(kernel):
    class Many:
        def __len__(self):
            return 2**30
    with pytest.raises(ValueError, match='too large'):
        _kernels.collapse_edges(np.zeros((3, 3)), Many(), 1)


def test_a_reduction_that_costs_the_shape_is_told(kernel):
    crumbs = Sphere(r=1, voxel_size=0.2)
    for i in range(1, 8):
        crumbs = crumbs | Sphere(r=1, voxel_size=0.2).translate([3 * i, 0, 0])
    with pytest.warns(UserWarning, match=r'32 triangles are left, not \d+: every '
                      r'piece, .* the volume went from 3\d\.?\d* to'):
        assert crumbs.render_surface_mesh(target_reduction=0.999).n_cells == 32
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        crumbs.render_surface_mesh(target_reduction=0.8)
        Cube(5, voxel_size=0.25).render_surface_mesh(target_reduction=0.95)


def test_four_triangles_are_the_least(kernel):
    """Also where none has an area to turn over."""
    faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]]
    for points in (TETRA[0], [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]):
        assert len(_kernels.collapse_edges(points, faces, 1)[1]) == 4


@pytest.mark.parametrize('bad', [float('nan'), float('inf')])
def test_a_point_without_a_place_is_refused(kernel, sphere32, bad):
    """One of them made every point of the result nan."""
    mesh = sphere32.render_surface_mesh().copy()
    mesh.points[5, 1] = bad
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    with pytest.raises(ValueError, match='nan or infinite'):
        _kernels.collapse_edges(mesh.points, faces, 100)


def test_the_place_of_the_part_does_not_count(kernel):
    """The kernel works in a box around 0.  Without it the squares lose their
    digits, and out there a ball of 10 mm comes out more than 1 mm off."""
    ball = Sphere(r=5, voxel_size=0.25).render_surface_mesh()
    points = ball.points.astype(float)
    faces = ball.faces.reshape(-1, 4)[:, 1:]
    near, corners = _kernels.collapse_edges(points, faces, 500)
    # Powers of two, which a float64 adds and multiplies without a rest
    far, same = _kernels.collapse_edges(points * 2**-10 + 2**14, faces, 500)
    assert np.array_equal(corners, same)
    assert np.abs((far - 2**14) * 2**10 - near).max() < 1e-4


def test_flat_faces_keep_well_shaped_triangles(kernel):
    """There every place costs nothing, and keep_shape decides."""
    box = Cube(size=[8, 8, 3], voxel_size=0.2).render_surface_mesh()
    small = mr.decimate(box, 0.9)
    a, b, c = (small.points[small.faces.reshape(-1, 4)[:, i]].astype(float)
               for i in (1, 2, 3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    sides = sum(((p - q) ** 2).sum(axis=1) for p, q in ((a, b), (b, c), (c, a)))
    shape = 2 * np.sqrt(3) * area / sides           # 1 for equal sides
    assert np.percentile(shape, 1) > 0.03


def test_the_kernel_refuses_points_that_are_not_there(kernel):
    with pytest.raises(ValueError, match='not there'):
        _kernels.collapse_edges(np.zeros((3, 3)), [[0, 1, 3], [0, 2, 1]], 1)


# --- largest_piece ---

def nested(*radii, at=(0, 0, 0)):
    """Balls in one another, solid and hollow by turns."""
    part = Sphere(r=radii[0], voxel_size=0.25)
    for i, r in enumerate(radii[1:]):
        ball = Sphere(r=r, voxel_size=0.25)
        part = part | ball if i % 2 else part - ball
    return part.translate(at) if any(at) else part


@pytest.mark.parametrize('stride', [1, 2])
def test_the_largest_piece_keeps_its_cavities(tmp_path, stride):
    """A hollow ball came out solid."""
    part = nested(5, 3)
    want = 4 / 3 * np.pi * (5**3 - 3**3)
    assert part.render_surface_mesh(
        only_largest_component=True, mc_stride=stride).volume == \
        pytest.approx(want, rel=0.04)
    part.export(str(tmp_path / 'part.stl'), only_largest_component=True,
                mc_stride=stride)
    assert pv.read(tmp_path / 'part.stl').volume == pytest.approx(want, rel=0.04)


def test_another_piece_goes_with_its_own_cavity():
    beside = nested(5, 3) | nested(2.5, 1.5, at=(9, 0, 0))
    inside = nested(6, 5, 3.5, 2)
    for part, outer, left in ((beside, 5, 3), (inside, 6, 5)):
        full = part.render_surface_mesh(mc_stride=1)
        assert mr.n_pieces(full) == 4
        mesh = mr.largest_piece(full)
        assert mr.n_pieces(mesh) == 2 and mr.closure_report(mesh)['watertight']
        assert mesh.volume == pytest.approx(
            4 / 3 * np.pi * (outer**3 - left**3), rel=0.04)


def test_a_piece_in_the_arms_of_the_largest_is_not_its_cavity():
    """In its box, and around a corner, but not inside it."""
    arms = Cube(10, voxel_size=0.25) - Cube(9, voxel_size=0.25).translate([1, 1, 1])
    part = arms | nested(3, 2, at=(5.5, 5.5, 5.5))
    full = part.render_surface_mesh(mc_stride=1)
    assert mr.n_pieces(full) == 3
    mesh = mr.largest_piece(full)
    assert mr.n_pieces(mesh) == 1
    assert mesh.volume == pytest.approx(1000 - 729, rel=0.02)


def test_the_largest_is_the_one_with_the_most_volume():
    """Not the one with the most triangles, which is the fine lattice."""
    lattice = GyroidCube(5, lattice_param=0.8, thresh1=-0.3, thresh2=0.3,
                         voxel_size=0.1).render_surface_mesh()
    block = Cube(5, voxel_size=0.5).render_surface_mesh().translate(
        [9, 0, 0], inplace=False)
    assert lattice.n_cells > 5 * block.n_cells
    mesh = mr.largest_piece(lattice.merge(block, merge_points=False))
    assert mesh.volume == pytest.approx(block.volume, rel=1e-5)


def test_a_mesh_of_one_piece_is_returned_as_it_is(sphere32):
    full = sphere32.render_surface_mesh()
    assert mr.largest_piece(full) is full
    assert mr.largest_piece(pv.PolyData()).n_cells == 0


# --- save_stl ---

def test_the_file_holds_the_triangles_as_they_are(tmp_path, sphere32):
    """Two boxes that share an edge: PyVista's save() turns part of it over."""
    points, faces = [], []
    for box in (pv.Box((0, 1, 0, 1, 0, 1)), pv.Box((1, 2, 1, 2, 0, 1))):
        box = box.triangulate()
        faces.append(box.faces.reshape(-1, 4)[:, 1:] + sum(map(len, points)))
        points.append(box.points)
    both = polydata(np.vstack(points), np.vstack(faces)).clean()
    assert mr.closure_report(both)['nonmanifold_edges'] == 1
    for mesh in (both, sphere32.render_surface_mesh()):
        mr.save_stl(mesh, tmp_path / 'part.stl')
        raw = (tmp_path / 'part.stl').read_bytes()
        assert len(raw) == mr.stl_bytes(mesh.n_cells)
        assert not raw.startswith(b'solid')
        back = np.frombuffer(raw[84:], dtype=[
            ('normal', '<f4', 3), ('corners', '<f4', (3, 3)), ('unused', '<u2')])
        want = mesh.points[mesh.faces.reshape(-1, 4)[:, 1:]]
        np.testing.assert_array_equal(back['corners'], want.astype('f4'))
        np.testing.assert_allclose(np.linalg.norm(back['normal'], axis=1), 1,
                                   atol=1e-5)
        assert pv.read(tmp_path / 'part.stl').n_cells == mesh.n_cells
    # The normals look out of the sphere
    middle = back['corners'].mean(axis=1)
    assert (np.einsum('ij,ij->i', middle, back['normal']) > 0).all()


@pytest.mark.parametrize('way', ['kernel', 'vtk'])
def test_an_export_that_decimates_writes_what_it_made(tmp_path, way, request):
    """VTK leaves this one with edges of four triangles."""
    request.getfixturevalue(way)
    h = (0.15, 0.15, 0.3)
    part = (Cylinder(h=8, r=5, center=True, voxel_size=h)
            & GyroidCube([10, 10, 8], lattice_param=[0.25, 0.25, 0.4],
                         thresh1=-0.45, thresh2=0.45, center=True,
                         voxel_size=h))
    options = dict(mc_stride=2, target_reduction=0.75, filter_first=False)
    mesh = part.render_surface_mesh(**options)
    part.export(str(tmp_path / 'part.stl'), only_largest_component=True,
                **options)
    back = pv.read(tmp_path / 'part.stl')
    assert back.volume == pytest.approx(mesh.volume, rel=1e-3)
    assert mr.closure_report(back)['watertight'] == (way == 'kernel')


# --- closure_report ---

def test_a_tetrahedron_is_closed():
    assert mr.closure_report(polydata(*TETRA)) == {
        'n_points': 4, 'n_faces': 4, 'open_edges': 0,
        'nonmanifold_edges': 0, 'watertight': True}


def test_a_missing_triangle_leaves_three_open_edges():
    report = mr.closure_report(polydata(TETRA[0], TETRA[1][:3]))
    assert report['open_edges'] == 3 and not report['watertight']


def test_two_solids_that_share_an_edge_are_not_manifold():
    points = TETRA[0] + [[0, -1, 0], [0, 0, -1]]
    faces = TETRA[1] + [[0, 1, 4], [0, 5, 1], [1, 5, 4], [0, 4, 5]]
    report = mr.closure_report(polydata(points, faces))
    assert report['nonmanifold_edges'] == 1 and report['open_edges'] == 0
    assert not report['watertight']


def test_three_triangles_on_one_edge_are_not_manifold():
    points = TETRA[0] + [[1, 1, 1]]
    report = mr.closure_report(polydata(points, TETRA[1] + [[0, 1, 4]]))
    assert report['nonmanifold_edges'] == 1 and report['open_edges'] == 2


def test_an_empty_mesh_is_not_watertight():
    report = mr.closure_report(pv.PolyData())
    assert report['n_faces'] == 0 and not report['watertight']


@pytest.mark.parametrize('at', [0.0, 5000.0])
def test_points_are_merged_before_edges_are_counted(tmp_path, at):
    """Each triangle of an STL file has points of its own."""
    mesh = Sphere(r=5, voxel_size=0.5).translate([at, 0, 0]
                                                 ).render_surface_mesh()
    apart = soup(mesh)
    assert apart.n_points == 3 * apart.n_cells
    report = mr.closure_report(apart)
    assert report['open_edges'] == 0 and report['watertight']
    mesh.save(tmp_path / 's.stl')
    assert mr.closure_report(pv.read(tmp_path / 's.stl'))['watertight']


def test_rounding_far_from_the_origin_does_not_open_a_mesh():
    """float32 has steps of 0.0005 at 5000, and two triangles can round the
    corner they share to neighbouring steps."""
    points = np.array(soup(polydata(*TETRA)).points)
    points[:, 0] += 5000
    points[0, 0] = np.nextafter(points[0, 0], np.float32(np.inf))
    mesh = polydata(points, np.arange(12).reshape(-1, 3))
    assert mr.closure_report(mesh)['watertight']


def test_near_points_count_as_one_only_within_the_tolerance():
    points = np.array(soup(polydata(*TETRA)).points)
    points[0] += 1e-3
    mesh = polydata(points, np.arange(12).reshape(-1, 3))
    assert mr.closure_report(mesh)['open_edges'] > 0
    assert mr.closure_report(mesh, tolerance=5e-3)['watertight']


def test_a_narrow_gap_is_a_gap():
    """A thousandth of a voxel is more than the rounding of coordinates."""
    ball = Sphere(r=5, voxel_size=0.25).render_surface_mesh()
    halves = [ball.clip_closed_surface(normal=n, origin=(0, 0, 0))
              for n in ('z', '-z')]
    apart = halves[0].translate((0, 0, -2.5e-4), inplace=False).merge(
        halves[1], merge_points=False)
    one = [mr.closure_report(h) for h in halves]
    assert all(r['watertight'] for r in one)
    both = mr.closure_report(apart)
    assert both['nonmanifold_edges'] == 0
    assert both['n_points'] == sum(r['n_points'] for r in one)


def test_a_triangle_of_no_width_is_left_out():
    for flat in ([0, 1, 4], [4, 1, 0], [1, 0, 4]):     # 4 is point 1 again
        mesh = polydata(TETRA[0] + [TETRA[0][1]], TETRA[1] + [flat])
        report = mr.closure_report(mesh)
        assert report['n_faces'] == 4 and report['watertight'], flat


def test_the_report_leaves_the_mesh_alone():
    mesh = soup(polydata(*TETRA))
    before = mesh.copy()
    mr.closure_report(mesh)
    assert mesh == before


# --- watertight_to_budget ---

@pytest.mark.parametrize('target', [20000, 4000, 2500])
def test_the_result_is_closed_and_within_the_budget(lattice, target):
    full = lattice.render_surface_mesh()
    assert full.n_cells > target
    mesh = mr.watertight_to_budget(lattice, target_tris=target)
    assert mr.closure_report(mesh)['watertight']
    assert 0.85 * target <= mesh.n_cells <= target
    assert mesh.volume == pytest.approx(full.volume, rel=0.02)


@pytest.mark.parametrize('max_mb', [0.5, 0.15])
def test_the_saved_file_is_within_the_byte_budget(tmp_path, lattice, max_mb):
    mesh = mr.watertight_to_budget(lattice, max_mb=max_mb)
    mesh.save(tmp_path / 'part.stl')
    size = (tmp_path / 'part.stl').stat().st_size
    assert size == mr.stl_bytes(mesh.n_cells) <= max_mb * 1e6
    assert size > 0.85 * max_mb * 1e6, "the budget is used"
    assert mr.closure_report(pv.read(tmp_path / 'part.stl'))['watertight']


def test_the_tighter_of_two_budgets_holds():
    assert mr._budget(1000, 1) == 1000
    assert mr._budget(10**6, 0.050084) == 1000
    assert mr._budget(None, 0.050083) == 999


@pytest.mark.parametrize('budget', [{}, {'target_tris': 3}, {'max_mb': 0.0001},
                                    {'target_tris': -5}])
def test_a_budget_no_mesh_can_meet_is_refused(sphere32, budget):
    with pytest.raises(ValueError):
        mr.watertight_to_budget(sphere32, **budget)


def test_a_mesh_already_small_enough_is_a_copy_of_the_full_one(sphere32):
    full = sphere32.render_surface_mesh()
    mesh = mr.watertight_to_budget(sphere32, target_tris=full.n_cells)
    assert mesh == full and mesh is not full, "changing it must not change the cache"


def test_render_options_reach_the_mesh(lattice):
    coarse = lattice.render_surface_mesh(mc_stride=2, cache=False).n_cells
    assert mr.watertight_to_budget(
        lattice, target_tris=10**6, mc_stride=2, cache=False).n_cells == coarse
    with pytest.raises(ValueError, match='target_reduction'):
        mr.watertight_to_budget(lattice, target_tris=100, target_reduction=0.5)


def test_a_finished_mesh_can_be_given_as_well(tmp_path, lattice):
    """Such as a textured one, or one read back from a file."""
    full = lattice.render_surface_mesh()
    full.save(tmp_path / 'full.stl')
    before = full.copy()
    for mesh in (full, soup(full), pv.read(tmp_path / 'full.stl')):
        small = mr.watertight_to_budget(mesh, target_tris=5000)
        assert mr.closure_report(small)['watertight']
        assert 4500 < small.n_cells <= 5000
        assert small.volume == pytest.approx(full.volume, rel=0.02)
    assert full == before
    whole = mr.watertight_to_budget(full, target_tris=10 ** 7)
    assert whole is not full and whole.n_cells == full.n_cells


def test_a_finished_mesh_takes_no_render_options(sphere32):
    with pytest.raises(TypeError, match='mc_stride'):
        mr.watertight_to_budget(sphere32.render_surface_mesh(),
                                target_tris=100, mc_stride=2)


def test_an_empty_part_is_refused():
    nothing = Cube(3, voxel_size=0.25) - Cube(3, voxel_size=0.25)
    with pytest.raises(mr.BudgetError, match='empty'):
        mr.watertight_to_budget(nothing, target_tris=100)


class Decimated:
    """A model whose full mesh decimates to the meshes given, in turn."""

    def __init__(self, full, results):
        self.full, self.results, self.asked = full, list(results), []
        outer = self

        class Mesh(pv.PolyData):
            def decimate(self, reduction):
                outer.asked.append(round((1 - reduction) * self.n_cells))
                return outer.results[min(len(outer.asked), len(outer.results)) - 1]
        self.mesh = Mesh(full)

    def render_surface_mesh(self, **options):
        return self.mesh


def holed(mesh, n=1):
    """Without the triangles around n points."""
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    return polydata(mesh.points, faces[(faces >= n).all(axis=1)])


@pytest.fixture
def vtk(monkeypatch):
    """VTK decimates, as it does without the compiled kernel."""
    monkeypatch.setattr(_kernels, 'collapse_edges', None)


@pytest.fixture
def ball(sphere32, vtk):
    full = sphere32.render_surface_mesh()
    return full, full.decimate(0.9)


def test_a_smaller_budget_is_tried_where_the_first_opens(ball):
    full, good = ball
    model = Decimated(full, [holed(good), holed(good), good])
    budget = good.n_cells + 100
    assert mr.watertight_to_budget(model, target_tris=budget) is good
    assert model.asked == [int(budget * s) for s in mr.TRIES[:3]]


def test_what_decimation_opened_is_repaired_once(ball, monkeypatch):
    full, good = ball
    torn, given = holed(good), []
    monkeypatch.setattr(mr, '_light_repair',
                        lambda mesh: given.append(mesh) or good)
    model = Decimated(full, [torn, holed(good, 2)])
    assert mr.watertight_to_budget(model, target_tris=good.n_cells) is good
    assert given == [torn], "the first try, the closest to the budget, and once"
    with pytest.raises(mr.BudgetError):
        mr.watertight_to_budget(Decimated(full, [torn]), repair=False,
                                target_tris=good.n_cells)
    assert len(given) == 1


def test_a_repair_that_loses_the_part_is_refused(ball, monkeypatch):
    """Repair tools drop what they can't sort out, on a lattice nearly all."""
    full, good = ball
    crumb = Sphere(r=1, voxel_size=0.25).render_surface_mesh().decimate(0.8)
    assert mr.closure_report(crumb)['watertight']
    monkeypatch.setattr(mr, '_light_repair', lambda mesh: crumb)
    with pytest.raises(mr.BudgetError, match=r'\d open and 0 .*repaired: 99.\d% of the volume lost'):
        mr.watertight_to_budget(Decimated(full, [holed(good)]),
                                target_tris=good.n_cells)


def test_a_closed_mesh_that_lost_volume_is_refused_unless_allowed(ball):
    full, good = ball
    thin = good.scale([1, 1, 0.9], inplace=False)
    with pytest.raises(mr.BudgetError, match='volume lost'):
        mr.watertight_to_budget(Decimated(full, [thin]), repair=False,
                                target_tris=good.n_cells)
    assert mr.watertight_to_budget(
        Decimated(full, [thin]), target_tris=good.n_cells,
        max_volume_change=0.15) is thin


def test_a_closed_mesh_that_gained_volume_is_refused(ball):
    full, good = ball
    with pytest.raises(mr.BudgetError, match='volume gained'):
        mr.watertight_to_budget(
            Decimated(full, [good.scale([1, 1, 1.1], inplace=False)]),
            repair=False, target_tris=good.n_cells)


def test_a_result_without_a_small_piece_is_refused_unless_allowed(ball):
    """It is under a hundredth of the volume, and may be the point of the part."""
    full, good = ball
    crumb = Sphere(r=0.5, voxel_size=0.1).render_surface_mesh().decimate(0.8)
    two = full.merge(crumb.translate([9, 0, 0], inplace=False),
                     merge_points=False)
    assert (mr.n_pieces(full), mr.n_pieces(two)) == (1, 2)
    budget = {'target_tris': good.n_cells, 'repair': False}
    with pytest.raises(mr.BudgetError, match='1 pieces and cavities instead of 2'):
        mr.watertight_to_budget(Decimated(two, [good]), **budget)
    assert mr.watertight_to_budget(Decimated(two, [good]), same_pieces=False,
                                   **budget) is good


def test_pymeshfix_keeps_every_piece(ball):
    pytest.importorskip('pymeshfix')
    _, good = ball
    crumb = good.scale(0.1, inplace=False).translate([9, 0, 0], inplace=False)
    torn = holed(good).merge(crumb, merge_points=False)
    mesh = mr._light_repair(torn)
    assert mr.closure_report(mesh)['watertight'] and mr.n_pieces(mesh) == 2


def test_a_closed_mesh_is_not_decimated_further_or_repaired(ball, monkeypatch):
    """Fewer triangles keep less of the volume, and there is no hole to close."""
    full, good = ball
    model = Decimated(full, [good.scale([1, 1, 0.9], inplace=False)])
    monkeypatch.setattr(mr, '_light_repair', lambda mesh: pytest.fail('repaired'))
    with pytest.raises(mr.BudgetError, match='volume lost'):
        mr.watertight_to_budget(model, target_tris=good.n_cells)
    assert len(model.asked) == 1


def test_a_result_over_the_budget_is_not_returned(ball):
    full, good = ball
    with pytest.raises(mr.BudgetError, match=f'{good.n_cells} triangles'):
        mr.watertight_to_budget(Decimated(full, [good]), repair=False,
                                target_tris=good.n_cells - 1)


def test_a_surface_open_from_the_start_is_refused(ball):
    full, _ = ball
    with pytest.raises(mr.BudgetError, match='not closed before'):
        mr.watertight_to_budget(Decimated(holed(full), []), target_tris=100)


def test_without_pymeshfix_the_error_says_how_to_get_it(ball, monkeypatch):
    full, good = ball
    real = builtins.__import__

    def no_meshfix(name, *args, **kwargs):
        if name == 'pymeshfix':
            raise ImportError(name)
        return real(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', no_meshfix)
    with pytest.raises(mr.BudgetError, match=r'pip install pymeshfix'):
        mr.watertight_to_budget(Decimated(full, [holed(good)]),
                                target_tris=good.n_cells)


def test_pymeshfix_closes_a_small_hole(ball):
    pytest.importorskip('pymeshfix')
    full, good = ball
    mesh = mr._light_repair(holed(good))
    assert mr.closure_report(mesh)['watertight']
    assert mesh.volume == pytest.approx(good.volume, rel=1e-3)


def test_a_part_that_cannot_be_kept_is_an_error_and_not_a_crumb():
    """Far too fine for its voxels: every closed mesh this small lost it."""
    fine = GyroidCube(6, lattice_param=3, voxel_size=0.1) & Cylinder(
        h=6, r=3, voxel_size=0.1)
    with pytest.raises(mr.BudgetError, match='Allow more triangles'):
        mr.watertight_to_budget(fine, target_tris=400)


def test_a_part_with_a_bore_keeps_it():
    part = Cube(10, voxel_size=0.25, center=True) - Cylinder(
        h=12, r=3, center=True, voxel_size=0.25)
    mesh = mr.watertight_to_budget(part, target_tris=1000)
    genus = 1 - (mesh.n_points - mesh.n_cells / 2) / 2
    assert genus == 1
