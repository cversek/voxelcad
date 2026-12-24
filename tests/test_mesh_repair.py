"""closure_report, and closed meshes under a budget (mesh_repair)."""
import builtins

import numpy as np
import pytest

import voxelcad.mesh_repair as mr
from voxelcad import Cube, Cylinder, GyroidCube, Sphere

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
    return mr.decimate(stub, 0.5)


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


def test_target_reduction_leaves_the_surface_closed():
    """VTK's decimation opens this one."""
    part = GyroidCube(8, lattice_param=0.3, thresh1=-0.3, thresh2=0.3,
                      voxel_size=0.25)
    full = part.render_surface_mesh()
    assert not mr.closure_report(full.decimate(0.9))['watertight']
    for cache in (True, False):
        mesh = part.render_surface_mesh(cache=cache,
                                        target_reduction=0.9)
        assert mr.closure_report(mesh)['watertight']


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
def ball(sphere32):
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
