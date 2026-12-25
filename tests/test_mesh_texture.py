"""Texture by moving the points of a mesh (mesh_texture)."""
import warnings

import numpy as np
import pytest

import voxelcad.mesh_texture as mt
from voxelcad import Cube, Cylinder, GyroidCube, Sphere
from voxelcad._vectors import face_normals
from voxelcad.mesh_repair import closure_report, watertight_to_budget
from voxelcad.mesh_texture import Tier, displace_texture

pv = pytest.importorskip("pyvista")
TIER = Tier(period=1.0, amplitude=0.4)


@pytest.fixture(scope='module')
def meshes():
    return {
        'cube': Cube(4, voxel_size=0.1, center=True).render_surface_mesh(),
        'sphere': Sphere(r=2, voxel_size=0.1).render_surface_mesh(),
        'gyroid': GyroidCube(5, lattice_param=0.3, thresh1=-0.5, thresh2=0.5,
                             voxel_size=0.1).render_surface_mesh()}


SHAPES = ['cube', 'sphere', 'gyroid']
each_shape = pytest.mark.parametrize('shape', SHAPES)
each_pattern = pytest.mark.parametrize('pattern', sorted(mt.PRIMITIVES))


def triangles(mesh):
    return mesh.faces.reshape(-1, 4)[:, 1:]


def euler(mesh):
    f = triangles(mesh)
    edges = np.unique(np.sort(np.vstack(
        [f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1), axis=0)
    return len(np.unique(f)) - len(edges) + len(f)


# --- the patterns ---

U, V = np.meshgrid(np.linspace(-3, 3, 1201), np.linspace(-3, 3, 1201),
                   indexing='ij')


@each_pattern
def test_a_pattern_runs_from_0_to_1_without_a_step(pattern):
    height = mt.PRIMITIVES[pattern](U, V)
    assert height.min() == pytest.approx(0, abs=0.01)
    assert height.max() == pytest.approx(1, abs=0.01)
    for axis in (0, 1):
        assert np.abs(np.diff(height, axis=axis)).max() < 0.012


@pytest.mark.parametrize('pattern,step', [
    ('pyramid', (1, 0)), ('pyramid', (0, 1)), ('octahedron', (1, 0)),
    ('octahedron', (0, 1)), ('cube_corner', (0, 1)),
    ('cube_corner', (3 ** 0.5 / 2, 0.5))])
def test_a_pattern_repeats_after_one_period(pattern, step):
    f = mt.PRIMITIVES[pattern]
    np.testing.assert_allclose(f(U + step[0], V + step[1]), f(U, V), atol=1e-9)
    half = f(U + step[0] / 2, V + step[1] / 2)
    assert np.abs(half - f(U, V)).max() > 0.4, "and not sooner"


def test_pyramids_meet_in_a_square_grid_and_octahedra_in_points():
    line = np.linspace(-2, 2, 81)
    assert np.all(mt._pyramid(line, 0 * line) == 0)
    assert mt._pyramid(0.5, 0.5) == mt._octahedron(0.5, 0.5) == 1
    assert mt._octahedron(0.5, 0.0) == 0.5 and mt._octahedron(0.0, 0.0) == 0


def test_a_surface_carries_the_pattern_of_the_axis_it_faces():
    """20 degrees off an axis the other two hardly show; half-way, both do."""
    at = np.array([[0.3, 0.5, 0.0], [0.3, 0.5, 0.0]])
    tilt = np.radians([20, 45])
    normals = np.column_stack([np.sin(tilt), 0 * tilt, np.cos(tilt)])
    along_z, along_x = mt._pyramid(0.3, 0.5), mt._pyramid(0.5, 0.0)
    height = mt._height(at, normals, Tier(1.0, 1.0), 'pyramid')
    assert height[0] == pytest.approx(along_z, abs=0.001)
    assert height[1] == pytest.approx((along_z + along_x) / 2)


def test_a_normal_counts_each_triangle_by_its_area():
    points = np.array([[0, 0, 0], [3, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    faces = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3]])
    normal = mt._point_normals(points, faces)[0]
    np.testing.assert_allclose(normal, np.array([1, 3, 3]) / 19 ** 0.5)


def test_cube_corners_have_three_faces_at_right_angles():
    """At the amplitude the docstring gives, 0.816 of the period."""
    u, v = np.random.default_rng(3).uniform(-3, 3, (2, 4000))
    f, d, k = mt._cube_corner, 1e-6, (2 / 3) ** 0.5
    slope = np.array([(f(u + d, v) - f(u - d, v)) / (2 * d),
                      (f(u, v + d) - f(u, v - d)) / (2 * d)]) * k
    normals = np.column_stack([-slope[0], -slope[1], np.ones(len(u))])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    faces, counts = np.unique(np.round(normals, 4) + 0.0, axis=0,
                              return_counts=True)
    faces = faces[counts > 100]
    assert len(faces) == 3
    np.testing.assert_allclose(faces @ faces.T, np.eye(3), atol=1e-3)


# --- the issue's invariants ---

@each_shape
@each_pattern
def test_the_triangles_stay_and_a_closed_mesh_stays_closed(
        meshes, shape, pattern):
    mesh = meshes[shape]
    done = displace_texture(mesh, [TIER, Tier(0.5, 0.2, 0.5, -1)], pattern)
    assert closure_report(done)['watertight']
    np.testing.assert_array_equal(triangles(done), triangles(mesh))
    assert euler(done) == euler(mesh)


def test_an_open_mesh_stays_as_open_as_it_was(meshes):
    mesh = meshes['sphere'].copy()
    mesh = pv.PolyData(mesh.points, mesh.faces.reshape(-1, 4)[5:])
    before = closure_report(mesh)['open_edges']
    assert before > 0
    assert closure_report(displace_texture(mesh, TIER))['open_edges'] == before


@each_shape
@each_pattern
def test_the_area_grows_with_the_amplitude(meshes, shape, pattern):
    mesh = meshes[shape]
    areas = [displace_texture(mesh, Tier(1.0, a), pattern).area
             for a in (0, 0.1, 0.2, 0.4)]
    assert areas[0] == pytest.approx(mesh.area, rel=1e-5)
    assert areas == sorted(areas) and areas[-1] > 1.1 * mesh.area


@each_pattern
@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('part', [
    lambda: Cube([8, 4, 2], voxel_size=0.1) | Cube([2, 4, 8], voxel_size=0.1),
    lambda: GyroidCube(5, lattice_param=0.4, thresh1=-0.6, thresh2=0.6,
                       voxel_size=0.1)], ids=['bracket', 'gyroid'])
def test_no_triangle_turns_over_in_an_inner_corner(part, sign, pattern):
    """There the relief of the two sides went through each other."""
    full = part().render_surface_mesh()
    tier = Tier(period=0.4, amplitude=0.16, sign=sign)
    f = triangles(full)
    before, after = (face_normals(np.asarray(m.points, dtype=float), f)
                     for m in (full, displace_texture(full, tier, pattern)))
    size = np.linalg.norm(before, axis=1)
    # A sliver of the rounding is none
    wide = size > 1e-3 * np.median(size)
    turned = np.einsum('ij,ij->i', before, after)[wide] < 0
    assert not turned.any()


def crossings(points, f):
    """Pairs of triangles without a common point of which one cuts the other."""
    from scipy.spatial import cKDTree
    corners = points[f]
    middle = corners.mean(axis=1)
    reach = np.linalg.norm(corners - middle[:, None], axis=2).max()
    pairs = cKDTree(middle).query_pairs(2 * reach, output_type='ndarray')
    shared = (f[pairs[:, 0]][:, :, None] == f[pairs[:, 1]][:, None]).any((1, 2))
    pairs = pairs[~shared]
    cut = np.zeros(len(pairs), dtype=bool)
    for flat, line in (pairs.T, pairs.T[::-1]):
        a, b, c = corners[flat].transpose(1, 0, 2)
        for k in range(3):
            start = corners[line, k]
            along = corners[line, (k + 1) % 3] - start
            # Where the edge start + t along meets a + u (b - a) + v (c - a)
            p = np.cross(along, c - a)
            det = np.sum((b - a) * p, axis=1)
            some = np.abs(det) > 1e-14
            det = np.where(some, det, 1.0)
            u = np.sum((start - a) * p, axis=1) / det
            q = np.cross(start - a, b - a)
            v = np.sum(along * q, axis=1) / det
            t = np.sum((c - a) * q, axis=1) / det
            cut |= some & (np.min([u, v, 1 - u - v, t, 1 - t], axis=0) > 1e-9)
    return int(cut.sum())


def fold(degrees, step=0.1, n=24):
    """Two flat sheets that meet at an angle, facing the room between them."""
    at = step * np.arange(-n, n + 1)
    half = np.radians(degrees) / 2
    s, y = (g.ravel() for g in np.meshgrid(at, at, indexing='ij'))
    points = np.column_stack([s * np.sin(half), y, np.abs(s) * np.cos(half)])
    m = 2 * n + 1
    i = np.arange(m * m).reshape(m, m)[:-1, :-1].ravel()
    f = np.vstack([np.column_stack([i, i + m, i + 1]),
                   np.column_stack([i + 1, i + m, i + m + 1])])
    return pv.PolyData(points, np.column_stack([np.full(len(f), 3), f]))


def test_crossings_are_counted():
    f = np.array([[0, 1, 2], [3, 4, 5]])
    flat = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    upright = np.array([[.2, .2, -.5], [.2, .2, .5], [2, 2, 0]], dtype=float)
    assert crossings(np.vstack([flat, upright]), f) == 1
    assert crossings(np.vstack([flat, upright + [0, 0, .6]]), f) == 0


@each_pattern
@pytest.mark.parametrize('amplitude', [0.2, 0.7])
@pytest.mark.parametrize('degrees', [60, 90, 120])
def test_two_sides_of_a_corner_do_not_cross(degrees, amplitude, pattern):
    """Each of their triangles may still face the right way when they do."""
    sheet = fold(degrees)
    f = triangles(sheet)
    assert crossings(np.asarray(sheet.points, dtype=float), f) == 0
    done = displace_texture(sheet, Tier(0.5, amplitude), pattern)
    assert crossings(np.asarray(done.points, dtype=float), f) == 0
    # and far from the corner the relief is whole
    points = np.asarray(sheet.points, dtype=float)
    normals = mt._calm(mt._point_normals(points, f),
                       mt._Neighbours(len(points), f))
    whole = mt._height(points, normals, Tier(0.5, amplitude), pattern)
    far = np.abs(points[:, 0]) > 1.9 * np.sin(np.radians(degrees) / 2)
    np.testing.assert_allclose(
        np.linalg.norm(done.points - points, axis=1)[far], whole[far],
        atol=1e-5)
    assert whole[far].max() > 0.4 * amplitude


def two_plates():
    return (Cube([4, 4, 1], voxel_size=0.1)
            | Cube([4, 4, 1], voxel_size=0.1).translate([0, 0, 1.6]))


@pytest.mark.parametrize('part,sign,amplitude', [
    (lambda: Cube([4, 4, 0.4], voxel_size=0.1), -1, 0.4), (two_plates, 1, 0.72)],
    ids=['thin plate', 'gap'])
def test_relief_deeper_than_there_is_room_for_does_not_cross(
        part, sign, amplitude):
    """Cut into a plate from both sides, or raised into a gap from both."""
    mesh = part().render_surface_mesh()
    with pytest.warns(UserWarning, match='too high for this part'):
        done = displace_texture(mesh, Tier(1.0, amplitude, sign=sign), 'pyramid')
    assert crossings(np.asarray(done.points, dtype=float), triangles(mesh)) == 0


@pytest.mark.parametrize('sign', [1, -1])
@pytest.mark.parametrize('reduction', [0.0, 0.5])
def test_sides_of_a_sharp_edge_do_not_cross(reduction, sign):
    """With exact=True the points lie on the edges, in rows of any width."""
    part = (Cube([2.4, 1.8, 1.4], voxel_size=0.1, center=True)
            - Cylinder(3, r=0.4, center=True, voxel_size=0.1)
            ).rotate([1, 1, 0], 25)
    mesh = part.render_surface_mesh(exact=True, target_reduction=reduction)
    f, points = triangles(mesh), np.asarray(mesh.points, dtype=float)
    assert crossings(points, f) == 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')     # that much of it was eased
        done = displace_texture(mesh, Tier(0.6, 0.12, sign=sign))
    assert crossings(np.asarray(done.points, dtype=float), f) == 0
    # by easing it at the edges, not all over
    assert np.linalg.norm(done.points - mesh.points, axis=1).mean() > 0.04


def test_relief_cut_into_thin_walls_does_not_cross(monkeypatch):
    """Nor where the outside of a lattice cuts its walls to a sharp edge,
    thinner than its triangles are long."""
    part = GyroidCube(5, lattice_param=0.4, thresh1=-0.6, thresh2=0.6,
                      voxel_size=0.1).render_surface_mesh()
    f, tier = triangles(part), Tier(0.4, 0.4, sign=-1)
    kept = displace_texture(part, tier)
    monkeypatch.setattr(mt, '_kept_apart', lambda points, normals, move: move)
    monkeypatch.setattr(mt, 'crossings',
                        lambda *a, **k: np.empty((0, 2), dtype=int))
    free = displace_texture(part, tier)
    kept, free = (crossings(np.asarray(m.points, dtype=float), f)
                  for m in (kept, free))
    assert free > 1000 and kept == 0


def test_rough_points_on_one_side_leave_the_relief_alone(meshes):
    """A mesh from voxels is rough, and a ball that may touch no point at all
    took a fifth of the relief of a round part."""
    ball = meshes['sphere']
    points, f = np.asarray(ball.points, dtype=float), triangles(ball)
    normals = mt._calm(mt._point_normals(points, f),
                       mt._Neighbours(len(points), f))
    move = mt._height(points, normals, Tier(1.0, 0.8), 'cube_corner')
    np.testing.assert_allclose(mt._kept_apart(points, normals, move), move)


def test_the_relief_is_eased_nowhere_else(meshes):
    cube = meshes['cube']
    points, f = np.asarray(cube.points, dtype=float), triangles(cube)
    near = mt._Neighbours(len(points), f)
    normals = mt._calm(mt._point_normals(points, f), near)
    move = mt._height(points, normals, TIER, 'cube_corner')
    assert np.array_equal(mt._eased(points, f, normals, move, near), move)


@pytest.mark.parametrize('voxel_size', [0.2, 0.1])
def test_a_round_part_keeps_its_relief(voxel_size):
    """It has no inner corner.  Along rough normals triangles turned over all
    the same, and a finer mesh lost half the relief."""
    ball = Sphere(r=5, voxel_size=voxel_size).render_surface_mesh()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        done = displace_texture(ball, Tier(period=2.0, amplitude=1.632))
    out = np.linalg.norm(done.points, axis=1)
    assert out.max() > 5 + 0.9 * 1.632
    wanted = mt._height(np.asarray(ball.points, dtype=float), np.asarray(
        ball.points) / np.linalg.norm(ball.points, axis=1)[:, None],
        Tier(2.0, 1.632), 'cube_corner')
    assert (out - np.linalg.norm(ball.points, axis=1)).sum() == pytest.approx(
        wanted.sum(), rel=0.04)


def test_much_easing_is_told(meshes):
    with pytest.warns(UserWarning, match=r'too high for this part: \d+% of it'):
        displace_texture(meshes['gyroid'], Tier(1.0, 1.2, sign=-1))


def test_a_cut_deeper_than_a_ball_can_take_is_eased_without_spikes():
    """Its relief met in the middle, and half the area was gone.  Eased point
    by point, spikes made it 2.6 times the area."""
    ball = Sphere(r=1, voxel_size=0.1).render_surface_mesh()
    done = displace_texture(ball, Tier(3.0, 0.8, 0.5, sign=-1), 'octahedron')
    assert 1 < done.area / ball.area < 1.4


@each_pattern
def test_no_point_moves_further_than_the_amplitudes(meshes, pattern):
    mesh = meshes['gyroid']
    tiers = [TIER, Tier(0.5, 0.2, phase=0.25)]
    moved = np.linalg.norm(
        displace_texture(mesh, tiers, pattern).points - mesh.points, axis=1)
    assert 0.35 < moved.max() <= 0.6 + 1e-5


# --- what the tiers mean ---

def test_the_texture_stands_out_and_a_negative_sign_cuts_in(meshes):
    mesh = meshes['sphere']
    radius = np.linalg.norm(mesh.points, axis=1)
    out = np.linalg.norm(displace_texture(mesh, TIER).points, axis=1)
    cut = np.linalg.norm(
        displace_texture(mesh, TIER._replace(sign=-1)).points, axis=1)
    assert (out >= radius - 1e-5).all() and out.max() > 2.3
    assert (cut <= radius + 1e-5).all() and cut.min() < 1.7


@each_pattern
def test_a_flat_face_carries_the_pattern_itself(meshes, pattern):
    """Along +z the pattern lies in x and y, at the period and phase given."""
    mesh = meshes['cube']
    top = (mesh.points[:, 2] > 1.9) & (
        np.abs(mesh.points[:, :2]).max(axis=1) < 1.5)
    assert top.sum() > 500
    done = displace_texture(mesh, Tier(0.8, 0.3, phase=0.25), pattern)
    right, up = (0.25 * s for s in mt._WHOLE_SHIFT.get(pattern, (1, 1)))
    x, y = mesh.points[top, 0], mesh.points[top, 1]
    want = 0.3 * mt.PRIMITIVES[pattern](x / 0.8 + right, y / 0.8 + up)
    np.testing.assert_allclose(
        done.points[top, 2] - mesh.points[top, 2], want, atol=2e-3)


def test_tiers_add_up(meshes):
    """Beside an edge a relief that is cut in can be eased."""
    mesh, a, b = meshes['cube'], TIER, Tier(0.5, 0.1, 0.5, -1)
    flat = np.sort(np.abs(mesh.points), axis=1)[:, 1] < 1.5
    both = displace_texture(mesh, [a, b]).points - mesh.points
    apart = (displace_texture(mesh, a).points
             + displace_texture(mesh, [b]).points - 2 * mesh.points)
    assert flat.sum() > 3000
    np.testing.assert_allclose(both[flat], apart[flat], atol=1e-5)


# --- the mesh that goes in ---

def test_a_mesh_read_from_a_file_does_not_tear(tmp_path, meshes):
    """An STL file gives each triangle points of its own, and in a mesh like
    that, the three normals at a corner would pull it apart."""
    points = meshes['cube'].points[triangles(meshes['cube'])].reshape(-1, 3)
    apart = pv.PolyData(points, np.column_stack(
        [np.full(len(points) // 3, 3), np.arange(len(points)).reshape(-1, 3)]))
    assert closure_report(displace_texture(apart, TIER))['watertight']


def test_the_points_keep_their_order_and_their_data(meshes):
    mesh = meshes['sphere'].copy()
    mesh.point_data['height'] = mesh.points[:, 2]
    mesh.cell_data['number'] = np.arange(mesh.n_cells)[::-1]
    done = displace_texture(mesh, TIER)
    np.testing.assert_array_equal(done.point_data['height'], mesh.points[:, 2])
    np.testing.assert_array_equal(done.cell_data['number'],
                                  mesh.cell_data['number'])
    assert (np.sum(done.points * mesh.points, axis=1) > 0).all()


def test_a_triangle_of_no_width_does_no_harm(meshes):
    """Merging drops it, so the triangles after it change their numbers."""
    mesh = meshes['sphere']
    faces = mesh.faces.reshape(-1, 4)
    flat = [[3, faces[0, 1], faces[0, 1], faces[0, 2]]]
    done = displace_texture(
        pv.PolyData(mesh.points, np.vstack([faces[:9], flat, faces[9:]])), TIER)
    np.testing.assert_allclose(done.points, displace_texture(mesh, TIER).points,
                               atol=1e-6)


def test_the_mesh_is_changed_only_when_asked(meshes):
    mesh = meshes['sphere'].copy()
    before = mesh.copy()
    done = displace_texture(mesh, TIER)
    assert mesh == before and done is not mesh
    assert displace_texture(mesh, TIER, in_place=True) is mesh
    np.testing.assert_array_equal(mesh.points, done.points)


def test_old_normals_do_not_come_along(meshes):
    mesh = meshes['sphere'].compute_normals(auto_orient_normals=False,
                                            split_vertices=False)
    mesh.point_data['height'] = mesh.points[:, 2]
    assert 'Normals' in mesh.point_data and 'Normals' in mesh.cell_data
    for in_place in (False, True):
        done = displace_texture(mesh, TIER, in_place=in_place)
        assert done.point_data.keys() == ['height']
        assert 'Normals' not in done.cell_data


def test_a_mesh_of_quads_is_cut_into_triangles():
    box = pv.Box(level=8, quads=True)
    done = displace_texture(box, Tier(1.0, 0.3), 'pyramid')
    assert done.is_all_triangles and done.n_cells == 2 * box.n_cells
    assert closure_report(done)['watertight'] and done.volume > box.volume


def pattern_height(primitive, u, v, period, phase=0.0):
    """Height of a tier on a flat face that looks along +z, 0 to 1."""
    points = np.column_stack([u, v, np.zeros_like(u)])
    up = np.tile([0.0, 0.0, 1.0], (len(points), 1))
    return mt._height(points, up, Tier(period, 1.0, phase), primitive)


@pytest.mark.parametrize("primitive", sorted(mt.PRIMITIVES))
def test_a_phase_is_a_fraction_of_the_period(primitive):
    u, v = np.random.default_rng(0).uniform(-5, 5, (2, 2000))
    base = pattern_height(primitive, u, v, 0.7)
    for whole in (1, -2, 5):
        np.testing.assert_allclose(
            pattern_height(primitive, u, v, 0.7, whole), base, atol=1e-9)
    quarter = pattern_height(primitive, u, v, 0.7, -0.25)
    np.testing.assert_allclose(
        pattern_height(primitive, u, v, 0.7, 0.75), quarter, atol=1e-9)
    assert np.abs(quarter - base).max() > 0.3


def facet_middles(primitive):
    """The middles of the facets of a pattern of period 1: where the height is
    half-way and its slope is the same all round."""
    n = 480
    u, v = (g.ravel() for g in np.meshgrid(*[np.arange(n) / n * 3] * 2))
    h = pattern_height(primitive, u, v, 1.0).reshape(n, n)
    slope = np.stack(np.gradient(h, 3 / n), -1)
    from scipy.ndimage import label, center_of_mass
    middles = []
    for way in np.unique(np.round(slope[5:-5:11, 5:-5:11].reshape(-1, 2), 2),
                         axis=0):
        facets, count = label(np.abs(slope - way).max(-1) < 0.02)
        for i in range(1, count + 1):
            rows, cols = np.nonzero(facets == i)
            if len(rows) > 320 and 1 < min(rows.min(), cols.min()) and \
                    max(rows.max(), cols.max()) < n - 2:
                middles.append(((cols.min() + cols.max()) / 2 * 3 / n,
                                (rows.min() + rows.max()) / 2 * 3 / n))
    return np.array(middles).T


@pytest.mark.parametrize("primitive", ['cube_corner', 'octahedron'])
def test_a_tier_of_half_the_period_sits_on_the_facets_at_phase_0(primitive):
    u, v = facet_middles(primitive)
    assert len(u) >= 8
    assert pattern_height(primitive, u, v, 0.5).min() > 0.97
    assert pattern_height(primitive, u, v, 0.5, 0.5).max() < 0.8


@pytest.mark.parametrize("phase", [float('nan'), float('inf')])
def test_a_phase_that_is_no_number_is_refused(meshes, phase):
    with pytest.raises(ValueError, match='phase must be a number'):
        displace_texture(meshes['cube'], Tier(1.0, 0.1, phase))


def test_one_tier_can_be_given_bare(meshes):
    want = displace_texture(meshes['cube'], [TIER]).points
    for tier in (TIER, (1.0, 0.4), [(1.0, 0.4)], ((1.0, 0.4),)):
        np.testing.assert_array_equal(
            displace_texture(meshes['cube'], tier).points, want)


def test_no_tiers_and_no_triangles_are_no_error(meshes):
    np.testing.assert_array_equal(
        displace_texture(meshes['cube'], []).points, meshes['cube'].points)
    assert displace_texture(pv.PolyData(), TIER).n_cells == 0


@pytest.mark.parametrize("shape", [Sphere, Cube])
def test_four_voxels_to_a_period_are_enough(shape):
    mesh = shape(3, voxel_size=0.1).render_surface_mesh(mc_stride=1)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        displace_texture(mesh, Tier(0.4, 0.05))
    with pytest.warns(UserWarning, match='3.[0-9] of their edges'):
        displace_texture(mesh, Tier(0.32, 0.05))


def test_triangles_too_large_for_the_period_are_told(meshes):
    with pytest.warns(UserWarning, match='too large for this texture'):
        displace_texture(meshes['cube'], [TIER, Tier(0.15, 0.1)])
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        displace_texture(meshes['cube'], TIER)


@pytest.mark.parametrize('tier', [Tier(0, 1), Tier(-1, 1), Tier(1, -0.1),
                                  Tier(1, 1, 0, 2), Tier(float('nan'), 1),
                                  Tier(1, float('nan')),
                                  Tier(1, float('inf'))])
def test_a_tier_that_makes_no_sense_is_refused(meshes, tier):
    with pytest.raises(ValueError, match='^The (period|amplitude|sign) '):
        displace_texture(meshes['cube'], tier)


def test_an_unknown_primitive_is_named_with_those_there_are(meshes):
    with pytest.raises(ValueError, match="'waffle'.*'cube_corner'"):
        displace_texture(meshes['cube'], TIER, 'waffle')


@each_shape
@each_pattern
@pytest.mark.parametrize('kept', [0.5, 0.3, 0.15])
def test_a_textured_mesh_goes_under_a_budget_and_stays_closed(
        meshes, shape, pattern, kept):
    """VTK's decimation alone leaves some of these open."""
    done = displace_texture(meshes[shape], TIER, pattern)
    budget = int(kept * done.n_cells)
    small = watertight_to_budget(done, target_tris=budget)
    assert small.n_cells <= budget
    assert closure_report(small)['watertight']
    assert small.area == pytest.approx(done.area, rel=0.04)
