"""lint(): a part against a vendor's rules, and a mesh under a file size.

Most parts here are exact solids, whose thinnest place is known to the last
digit, and each lies along the axes and turned.
"""
import dataclasses

import numpy as np
import pytest
import pyvista as pv

from voxelcad import Cube, Cylinder, GyroidCube, Sphere
from voxelcad import _mesh_rays
from voxelcad.mesh_repair import closure_report
from voxelcad.mfg import (SHAPEWAYS_STERLING_SILVER, VendorRules,
                          fit_to_byte_budget, lint)

VS = 0.1
RULES = VendorRules("Test", min_wall=0.6, min_wire_unsupported=1.0,
                    min_wire_supported=0.8, clearance=0.3,
                    bbox_max=(15, 20, 30), max_parts=2, max_file_mb=20)
both_ways = pytest.mark.parametrize('turned', [False, True],
                                    ids=['along', 'turned'])


# --- exact solids ---

def turn(mesh, turned=True):
    return (mesh.rotate_vector((1, 2, 0.7), 37, inplace=False) if turned
            else mesh)


def solid(points, faces):
    return pv.PolyData(np.array(points, float),
                       np.column_stack([np.full(len(faces), 3), faces]))


def flipped(mesh):
    return solid(mesh.points, mesh.faces.reshape(-1, 4)[:, [0, 3, 2, 1]][:, 1:])


def box(x, y, z, at=(0, 0, 0)):
    return pv.Box(np.column_stack([at, np.add(at, (x, y, z))]).ravel()
                  ).triangulate().clean()


def together(*meshes):
    return pv.merge(list(meshes), merge_points=False).extract_surface(
        algorithm='dataset_surface').triangulate()


def prism(outline, length, holes=()):
    from vtkmodules.vtkFiltersGeneral import vtkContourTriangulator
    rings = [np.asarray(r, float) for r in (outline, *holes)]
    flat = pv.PolyData()
    flat.points = np.vstack([np.column_stack([r, 0 * r[:, 0]]) for r in rings])
    lines, at = [], 0
    for r in rings:
        lines += [len(r) + 1, *range(at, at + len(r)), at]
        at += len(r)
    flat.lines = lines
    fill = vtkContourTriangulator()
    fill.SetInputData(flat)
    fill.Update()
    mesh = pv.wrap(fill.GetOutput()).extrude(
        (0, 0, length), capping=True).triangulate().clean()
    mesh = mesh.compute_normals(auto_orient_normals=True, split_vertices=False)
    return solid(mesh.points, mesh.faces.reshape(-1, 4)[:, 1:])


def circle(r, x=0.0, n=32):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([x + r * np.cos(a), r * np.sin(a)])


def turned_part(outline, n=32):
    """(r, z) from axis to axis, once around."""
    k = len(outline) - 2
    points = [(0, 0, outline[0][1]), (0, 0, outline[-1][1])]
    for r, z in outline[1:-1]:
        points += [(x, y, z) for x, y in circle(r, n=n)]
    faces = []
    for j in range(n):
        def at(i, j):
            return 2 + i * n + j % n
        faces += [(0, at(0, j + 1), at(0, j)),
                  (1, at(k - 1, j), at(k - 1, j + 1))]
        for i in range(k - 1):
            faces += [(at(i, j), at(i, j + 1), at(i + 1, j + 1)),
                      (at(i, j), at(i + 1, j + 1), at(i + 1, j))]
    return solid(points, faces)


def fin(t):
    return prism([(-3, 0), (3, 0), (3, 3), (t / 2, 3), (t / 2, 6), (-t / 2, 6),
                  (-t / 2, 3), (-3, 3)], 6)


def pin(d, length=4):
    return turned_part([(0, -3), (3, -3), (3, 0), (d / 2, 0), (d / 2, length),
                        (0, length)])


def grooved_plate(t, width):
    a, b = 1 - t / 2, 1 + t / 2
    return prism([(0, 0), (3, 0), (3, a), (3 + width, a), (3 + width, 0),
                  (6, 0), (6, 2), (3 + width, 2), (3 + width, b), (3, b),
                  (3, 2), (0, 2)], 6)


def grooved_rod(d, width):
    return turned_part([(0, -4), (3, -4), (3, -width / 2), (d / 2, -width / 2),
                        (d / 2, width / 2), (3, width / 2), (3, 4), (0, 4)])


def hourglass(d, r=1.0):
    z = np.linspace(-r, r, 41)
    waist = d / 2 + r - np.sqrt(np.maximum(0, r * r - z * z))
    return turned_part([(0, -4), (3, -4), (3, -r), *zip(waist, z), (3, r),
                        (3, 4), (0, 4)])


def two_bores(t):
    x = 1.5 + t / 2
    return prism([(-5, -4), (5, -4), (5, 4), (-5, 4)], 6,
                 [circle(1.5, -x), circle(1.5, x)])


def blind_hole(floor, d):
    return turned_part([(0, 0), (4, 0), (4, 3), (d / 2, 3), (d / 2, floor),
                        (0, floor)])


def drilled(floor):
    """A blind hole with a pointed bottom."""
    return turned_part([(0, 0), (4, 0), (4, 4), (1, 4), (1, floor + 0.8),
                        (0, floor)])


def scored(t, below=0.0):
    """A plate with a V groove, and another one below."""
    under = [(4 - below, -below), (4, 0), (4 + below, -below)] if below else []
    return prism([(0, -below), *under, (8, -below), (8, t + 1.5),
                  (5.5, t + 1.5), (4, t), (2.5, t + 1.5), (0, t + 1.5)], 6)


def slot(t):
    return prism([(0, 0), (6, 0), (6, 3), (3 + t, 3), (3 + t, 1), (3, 1),
                  (3, 3), (0, 3)], 6)


def wedge(angle):
    x = 6 * np.tan(np.radians(angle / 2))
    return prism([(-x, 0), (x, 0), (0, 6)], 6)


def crossed(t):
    """Two cubes, one edge of each facing the other's at right angles."""
    a = box(3, 3, 3, (-1.5, -1.5, -1.5))
    half = 1.5 * np.sqrt(2)
    return together(
        a.rotate_x(45, inplace=False).translate((0, 0, -half - t / 2), inplace=False),
        a.rotate_y(45, inplace=False).translate((0, 0, half + t / 2), inplace=False))


# --- VoxelCAD parts ---

def block(x=6, y=6, z=3, at=(0, 0, 0)):
    return Cube([x, y, z], voxel_size=VS, center=True).translate(at)


def rod(d, h, at=(0, 0, 0)):
    return Cylinder(h=h, r=d / 2, voxel_size=VS, center=True).translate(at)


def model_fin(t):
    return block() | block(t, 5, 3, (0, 0, 2.6))


def mesh_of(part, turned=False):
    return turn(part.render_surface_mesh(cache=False), turned)


def not_passed(report):
    return [c.rule for c in report.checks if not c.passed]


# --- the issue's invariants ---

def test_nothing_is_changed():
    part = model_fin(0.3)
    part.render_volume()
    voxels, mesh = part.voxel_data.copy(), mesh_of(part)
    before = mesh.copy()
    lint(mesh, RULES)
    assert mesh == before
    lint(part, RULES)
    np.testing.assert_array_equal(part.voxel_data, voxels)


@both_ways
@pytest.mark.parametrize('part', [
    box(6, 6, 6), box(3, 7, 1.3), blind_hole(1.3, 2), slot(0.5), wedge(35),
    prism(circle(4), 5, [circle(2.6)]), grooved_plate(1.1, 1),
    pv.Sphere(radius=2, theta_resolution=40, phi_resolution=40).clean(),
    turned_part([(0, 0), (2, 0), (0, 5)]), pin(1.05), fin(0.8),
    lambda: block(), lambda: Sphere(r=2.5, voxel_size=VS), lambda: rod(5, 4),
    lambda: model_fin(1.0), lambda: block() - rod(2, 9)],
    ids=['cube', 'plate', 'hole', 'slot', 'wedge', 'tube', 'grooves', 'ball',
         'cone', 'pin', 'fin', 'voxel cube', 'voxel ball', 'voxel disc',
         'voxel fin', 'voxel bore'])
def test_a_clean_part_passes_every_rule(part, turned):
    """Its sharp edges are no thin walls, whichever way it lies."""
    mesh = mesh_of(part(), turned) if callable(part) else turn(part, turned)
    report = lint(mesh, RULES)
    assert report.passed, str(report)
    assert str(report).endswith("RESULT: PASS")


def test_the_predicted_file_size_is_the_real_one(tmp_path):
    mesh = mesh_of(block())
    mesh.save(tmp_path / 'part.stl')
    assert round(lint(mesh, RULES)['file size'].measured * 1e6) == (
        tmp_path / 'part.stl').stat().st_size


@pytest.mark.parametrize('max_mb', [1.0, 0.1])
def test_a_mesh_fits_its_byte_budget(tmp_path, max_mb):
    mesh = mesh_of(GyroidCube(5, lattice_param=0.3, thresh1=-0.5, thresh2=0.5,
                              voxel_size=VS))
    before = mesh.copy()
    small = fit_to_byte_budget(mesh, max_mb)
    small.save(tmp_path / 'part.stl')
    assert 0.8e6 * max_mb < (tmp_path / 'part.stl').stat().st_size <= (
        1e6 * max_mb)
    assert closure_report(small)['watertight'] and mesh == before


# --- thin places ---

THIN = {
    'sheet': (box(6, 6, 0.02), 'min wall', 0.02),
    'fin': (fin(0.3), 'min wall', 0.3),
    'just too thin': (fin(0.58), 'min wall', 0.58),
    'web': (grooved_plate(0.1, 1.0), 'min wall', 0.1),
    'narrow web': (grooved_plate(0.1, 0.4), 'min wall', 0.1),
    'floor': (blind_hole(0.2, 1.2), 'min wall', 0.2),
    'pointed hole': (drilled(0.2), 'min wall', 0.2),
    'one V': (scored(0.2), 'min wall', 0.2),
    'two V': (scored(0.2, 1.5), 'min wall', 0.2),
    'lopsided groove': (prism([(0, 0), (8, 0), (8, 3), (6.5, 3), (4, 0.3),
                               (3.9, 0.3), (3.9, 3), (0, 3)], 6), 'min wall', 0.3),
    'bores 0.2': (two_bores(0.2), 'min wall', 0.2),
    'bores 0.4': (two_bores(0.4), 'min wall', 0.4),
    'crossed hollows': (together(box(8, 8, 12, (-4, -4, -6)),
                                 flipped(crossed(0.3))), 'min wall', 0.3),
    'pin': (pin(0.7), 'wire', 0.7),
    'short pin': (pin(0.5, 0.6), 'wire', 0.5),
    'neck': (grooved_rod(0.4, 1.0), 'wire', 0.4),
    'neck in a narrow groove': (grooved_rod(0.7, 0.35), 'wire', 0.7),
    'hourglass': (hourglass(0.3), 'wire', 0.3),
    'V neck': (turned_part([(0, -4), (3, -4), (3, -3), (0.2, 0), (3, 3),
                            (3, 4), (0, 4)]), 'wire', 0.4),
    'gap': (together(box(4, 4, 4), box(4, 4, 4, (4.02, 0, 0))), 'clearance',
            0.02),
    'slot': (slot(0.2), 'clearance', 0.2),
    'crossed edges': (crossed(0.1), 'clearance', 0.1),
    'corner to face': (together(
        box(6, 6, 2, (-3, -3, -2.1)), turned_part([(0, 0), (2, 2), (0, 4)], 4)),
        'clearance', 0.1),
}


@both_ways
@pytest.mark.parametrize('name', THIN)
def test_a_thin_place_fails_and_is_measured(name, turned):
    mesh, rule, thickness = THIN[name]
    report = lint(turn(mesh, turned), RULES)
    assert not_passed(report) == [rule], str(report)
    assert report[rule].passed is False
    # Round parts have 32 facets, and it matters where a ray meets them
    assert report[rule].measured == pytest.approx(thickness, rel=0.02, abs=2e-5)
    assert f"RESULT: FAIL ({rule})" in str(report)


@pytest.mark.parametrize('angle,passes', [(90, True), (32, True), (28, False),
                                          (15, False)])
def test_a_wedge_is_an_edge_until_it_is_a_blade(angle, passes):
    assert (lint(turn(wedge(angle)), RULES)['min wall'].passed
            is True) is passes


def test_each_patch_as_wide_as_the_limit_holds_a_start():
    """However long and thin the triangles are, no point is further than half
    the limit from the middle of a piece."""
    rng = np.random.default_rng(1)
    corners = rng.uniform(0, 9, (12, 3, 3))
    corners[:4, 2] = corners[:4, 1] + 0.01
    pieces, parent = _mesh_rays._cut(corners, _mesh_rays.SPACING * 0.3, 10 ** 9)
    starts = pieces.mean(axis=1)
    for k in range(len(corners)):
        weights = rng.dirichlet(np.ones(3), 200)
        points = weights @ corners[k]
        off = np.linalg.norm(points[:, None] - starts[parent == k], axis=2)
        assert off.min(axis=1).max() <= 0.15


def test_a_part_in_metres_is_too_small():
    report = lint(box(0.01, 0.01, 0.01), SHAPEWAYS_STERLING_SILVER)
    assert not_passed(report) == ['least size', 'wire']


# --- wires ---

@both_ways
@pytest.mark.parametrize('part,passed', [
    (pin(0.7), False), (pin(0.9), None), (pin(1.1), True),
    (box(0.9, 1.2, 9), None),
    (pv.ParametricTorus(ringradius=4, crosssectionradius=0.35, u_res=90,
                        v_res=40).triangulate().clean(), False)],
    ids=['0.7', '0.9', '1.1', 'bar 0.9', 'hoop 0.7'])
def test_between_the_limits_of_a_wire_a_person_has_to_look(part, passed, turned):
    report = lint(turn(part, turned), RULES)
    assert report['wire'].passed is passed
    assert not_passed(report) == ([] if passed else ['wire'])
    assert ("both ends held?" in str(report)) is (passed is None)


def bars(d, pitch=3, upright=False):
    ends = [-pitch / 2, pitch / 2]
    long = pitch + d
    part = None
    for a in ends:
        for b in ends if upright else [0]:
            each = [rod(d, long).rotate_y(90).translate([0, a, b]),
                    rod(d, long).rotate_x(90).translate([a, 0, b])]
            if upright:
                each.append(rod(d, long).translate([a, b, 0]))
            for bar in each:
                part = bar if part is None else part | bar
    return part


@pytest.mark.parametrize('part', [
    bars(0.7, 4) | (block(9, 9, 2) - block(6, 6, 4)), bars(0.7, upright=True),
    block(6, 6, 0.9) | rod(0.7, 6).rotate_y(90).translate([5.5, 0, 0]),
    block(6, 6, 1.2) | block(2, 1.3, 0.7, (3.2, 0, 0))],
    ids=['screen in a frame', 'lattice', 'wire on the edge of a plate',
         'short tab on a thicker one'])
def test_wires_that_run_into_something_are_wires(part):
    assert lint(mesh_of(part), RULES)['wire'].passed is False


def test_a_rough_wire_is_measured_through_its_middle():
    """Askew rays that cut off a side of it read 1.02."""
    part = rod(1.1, 6).rotate_x(45).rotate_y(10)
    check = lint(mesh_of(part), RULES)['wire']
    assert check.passed and check.measured == pytest.approx(1.1, abs=0.06)


@both_ways
@pytest.mark.parametrize('part', [
    box(6, 6, 0.7), fin(0.7), prism(circle(4), 5, [circle(3.3)]),
    prism([(-5, -3), (5, -3), (5, 0), (1.06, 0), (0.35, 4), (-0.35, 4),
           (-1.06, 0), (-5, 0)], 6)], ids=['sheet', 'fin', 'tube', 'taper'])
def test_the_corner_of_a_wall_is_no_wire(part, turned):
    report = lint(turn(part, turned), RULES)
    assert report.passed, str(report)


# --- the other rules ---

@pytest.mark.parametrize('size,fits', [
    ((19, 2, 2), True), ((2, 2, 29), True), ((19, 14, 14), True),
    ((19, 16, 16), False), ((2, 2, 31), False)])
def test_the_part_may_lie_any_way_round_in_the_box(size, fits):
    assert lint(box(*size), RULES)['size'].passed is fits


@pytest.mark.parametrize('size,fits', [
    ((0.6, 3, 2.4), True), ((3, 0.5, 3), False), ((3, 1, 2), False)])
def test_a_part_can_be_too_small(size, fits):
    small = dataclasses.replace(RULES, bbox_min=(2.4, 2.4, 0.6))
    assert lint(box(*size), small)['least size'].passed is fits
    with pytest.raises(KeyError):
        lint(box(*size), RULES)['least size']


def test_a_cavity_is_no_part_of_its_own():
    one = block(5, 5, 5) - block(2, 2, 2)
    assert lint(mesh_of(one), RULES)['parts'].measured == 1
    apart = [box(2, 2, 2, (x, 0, 0)) for x in (-4, 0, 4)]
    assert lint(together(*apart[:2]), RULES)['parts'].passed
    three = lint(together(*apart), RULES)
    assert three['parts'].measured == 3 and not_passed(three) == ['parts']


def test_a_file_that_is_too_large_fails():
    small = dataclasses.replace(RULES, max_file_mb=0.5)
    assert not_passed(lint(mesh_of(block()), small)) == ['file size']


@pytest.mark.parametrize('off', ['min_wall', 'clearance'])
def test_a_limit_of_zero_is_no_limit(off):
    part = fin(0.3) if off == 'min_wall' else slot(0.1)
    assert lint(part, dataclasses.replace(RULES, **{off: 0})).passed


def test_an_empty_part_is_refused():
    with pytest.raises(ValueError, match='empty'):
        lint(pv.PolyData(), RULES)
    with pytest.raises(ValueError, match='empty'):
        lint(block(at=(-5, 0, 0)) & block(at=(9, 0, 0)), RULES)


# --- what it can not tell ---

MEASURED = ['min wall', 'wire', 'clearance']


def test_what_an_open_mesh_can_not_tell_is_left_open():
    mesh = box(6, 6, 3)
    holed = solid(mesh.points, mesh.faces.reshape(-1, 4)[1:, 1:])
    report = lint(holed, RULES)
    assert report['closed'].passed is False and report['closed'].measured == 3
    assert all(report[rule].passed is None for rule in MEASURED)
    assert not report.passed


def one_flipped(mesh):
    faces = mesh.faces.reshape(-1, 4)[:, 1:].copy()
    faces[5] = faces[5, ::-1]
    return solid(mesh.points, faces)


@both_ways
@pytest.mark.parametrize('part,word', [
    (together(box(4, 4, 4), box(4, 4, 4, (3, 1, 1))), 'cross'),
    (together(box(6, 6, 6), pv.Sphere(radius=1, center=(3, 3, 6.9)).clean()),
     'cross'),
    (together(box(6, 6, 6), pv.Cone(center=(3, 3, 6.96), height=2, radius=1,
                                    direction=(0, 0, -1), resolution=24
                                    ).triangulate().clean()), 'cross'),
    (together(box(8, 8, 8), box(1, 1, 1, (3, 3, 3))), 'inside out'),
    (flipped(box(4, 4, 4)), 'inside out'),
    (one_flipped(box(4, 4, 4)), 'wrong way')],
    ids=['deep', 'some', 'just the tip', 'one in the other', 'all', 'one triangle'])
def test_shells_that_are_wrong_are_named_and_not_measured(part, word, turned):
    report = lint(turn(part, turned), RULES)
    assert word in report['shells'].found
    assert not_passed(report) == ['shells', *MEASURED]
    assert "RESULT: LOOK CLOSER (shells" in str(report)


@both_ways
def test_a_burr_of_a_thousandth_is_no_wall(turned):
    burr = prism([(0, 0), (6, 0), (6, 3), (3.001, 3), (3.001, 3.001),
                  (3, 3.001), (3, 3), (0, 3)], 6)
    assert lint(turn(burr, turned), RULES).passed


@pytest.mark.parametrize('outline,found', [
    ([(0.35, 0), (0.35, 1)], "0.70 mm"),
    ([(0.6, 0), (0.6, 0.2), (0.2, 0.7), (0.6, 1.2), (0.6, 1.4)], "0.40 mm")],
    ids=['pin', 'V neck'])
def test_a_fine_round_part_is_measured_for_all_its_narrow_facets(outline, found):
    """They are as narrow as the burr."""
    outline = [(0, 0), *outline, (0, outline[-1][1])]
    check = lint(turned_part(outline, n=800), RULES)['wire']
    assert check.passed is False and check.found.startswith(found)


def test_a_sharp_groove_in_a_mesh_of_tiny_triangles():
    """All as low as a burr, but not alone."""
    plate = prism([(0, 0), (1, 0), (1, 0.35), (0.65, 0.35), (0.5, 0.1),
                   (0.35, 0.35), (0, 0.35)], 0.4).subdivide(6).clean()
    check = lint(turn(plate), RULES)['min wall']
    assert check.measured == pytest.approx(0.1, abs=0.001)


def test_a_fold_that_decimation_leaves_is_no_gap():
    """One small triangle of a flat face lies on its back over the next."""
    mesh = box(6, 6, 6).subdivide(4).clean()
    faces, points = mesh.faces.reshape(-1, 4)[:, 1:], np.array(mesh.points)
    corner = np.argmin(np.linalg.norm(points - (3, 3, 6), axis=1))
    for face in faces[(faces == corner).any(axis=1)]:
        across = points[face[face != corner]].mean(axis=0) - points[corner]
        folded = points.copy()
        folded[corner] += 1.05 * across         # 0.01 mm past the far side
        report = lint(solid(folded, faces), RULES)
        assert report.passed, str(report)


def test_far_from_the_origin_a_file_rounds_the_part_away():
    """STL files hold about 7 digits."""
    for far, word in ((3000, 'sound'), (90000, 'too far')):
        report = lint(pin(0.7).translate((far, 0, -far), inplace=False), RULES)
        assert word in report['shells'].found
        assert report['wire'].passed is (False if far == 3000 else None)


@pytest.mark.parametrize('thickness,passed', [
    (0.5, False), (0.58, None), (0.62, None), (0.7, True)])
def test_a_coarse_mesh_near_the_limit_asks_for_a_closer_look(thickness, passed):
    """20 facets around: the round tube they stand for may be either."""
    tube = prism(circle(4, n=20), 5, [circle(
        4 - thickness / np.cos(np.pi / 20), n=20)])
    assert lint(turn(tube), RULES)['min wall'].passed is passed


def test_a_flat_wall_of_just_the_limit_passes():
    for t, passed, found in ((0.6, True, "0.60 mm"), (0.5984, False, "0.598 mm")):
        check = lint(turn(fin(t)), RULES)['min wall']
        assert (check.passed, check.found) == (passed, found)


# --- meshes and reports ---

@pytest.mark.parametrize('part', [
    model_fin(0.3), block() - block(0.2, 9, 2, (0, 0, 1.5)), block()],
    ids=['fin', 'slot', 'block'])
def test_a_model_and_its_mesh_get_the_same_verdicts(part):
    assert str(lint(part, RULES)) == str(lint(mesh_of(part), RULES))


def test_a_mesh_with_points_of_its_own_per_triangle(tmp_path):
    mesh_of(model_fin(0.3)).save(tmp_path / 'part.stl')
    report = lint(pv.read(tmp_path / 'part.stl'), RULES)
    assert not_passed(report) == ['min wall']
    assert report['parts'].measured == 1


def test_a_report_can_be_asked_and_printed():
    report = lint(mesh_of(block()), SHAPEWAYS_STERLING_SILVER)
    assert report['parts'].limit == 2
    with pytest.raises(KeyError):
        report['colour']
    lines = str(report).splitlines()
    assert len(lines) == len(report.checks) + 2 and lines[0].startswith(
        "Shapeways")


def test_the_preset_is_what_the_vendor_publishes():
    s = SHAPEWAYS_STERLING_SILVER
    assert (s.min_wall, s.min_wire_supported, s.min_wire_unsupported,
            s.clearance, s.bbox_max, s.bbox_min, s.max_parts) == (
                0.6, 0.8, 1.0, 0.3, (89, 89, 100), (2.4, 2.4, 0.6), 2)
    assert s.source.startswith("https://www.shapeways.com/materials/")
