"""lint(): a part against a vendor's rules, and a mesh under a file size."""
import dataclasses

import numpy as np
import pytest
import pyvista as pv

from voxelcad import Cube, Cylinder, GyroidCube, Sphere
from voxelcad.mesh_repair import closure_report
from voxelcad.mfg import (SHAPEWAYS_STERLING_SILVER, VendorRules, _voxelize,
                          fit_to_byte_budget, lint)

VS = 0.1
RULES = VendorRules("Test", min_wall=0.6, min_wire_unsupported=1.0,
                    min_wire_supported=0.8, clearance=0.3,
                    bbox_max=(12, 20, 30), max_parts=2, max_file_mb=20)


def block(x=6, y=6, z=3, at=(0, 0, 0)):
    return Cube([x, y, z], voxel_size=VS, center=True).translate(at)


def rod(d, h, at=(0, 0, 0)):
    return Cylinder(h=h, r=d / 2, voxel_size=VS, center=True).translate(at)


def fin(t):
    return block() | block(t, 5, 3, (0, 0, 2.6))


def pin(d):
    return block() | rod(d, 4, (0, 0, 3))


def bridge(d):
    return block(at=(0, 0, -4)) | block(at=(0, 0, 4)) | rod(d, 6)


def slot(t):
    return block() - block(t, 9, 2, (0, 0, 1.5))


def mesh_of(part, turned=False):
    mesh = part.render_surface_mesh(cache=False)
    if turned:
        mesh = mesh.rotate_vector((1, 2, 0.7), 37, inplace=False)
    return mesh


def not_passed(report):
    return [c.rule for c in report.checks if not c.passed]


# --- the issue's invariants ---

def test_nothing_is_changed():
    part = fin(0.3)
    part.render_volume()
    voxels, mesh = part.voxel_data.copy(), mesh_of(part)
    before = mesh.copy()
    lint(mesh, RULES)
    assert mesh == before
    lint(part, RULES)
    np.testing.assert_array_equal(part.voxel_data, voxels)


@pytest.mark.parametrize('turned', [False, True])
@pytest.mark.parametrize('part', [
    block(), Sphere(r=2.5, voxel_size=VS), rod(5, 4), fin(1.0),
    block() - rod(2, 9)], ids=['block', 'ball', 'disc', 'thick fin', 'bore'])
def test_a_clean_part_passes_every_rule(part, turned):
    """Its sharp edges are no thin walls, whichever way it lies."""
    report = lint(mesh_of(part, turned), RULES)
    assert report.passed, str(report)
    assert str(report).endswith("RESULT: PASS")


@pytest.mark.parametrize('turned', [False, True])
@pytest.mark.parametrize('thickness', [0.2, 0.3, 0.4])
def test_a_thin_wall_fails_and_is_measured(thickness, turned):
    report = lint(mesh_of(fin(thickness), turned), RULES)
    assert not_passed(report) == ['min wall'] and not report.passed
    assert report['min wall'].measured == pytest.approx(thickness, abs=0.101)
    assert "RESULT: FAIL (min wall)" in str(report)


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


@pytest.mark.parametrize('angle,passes', [(90, True), (45, True), (20, False)])
def test_a_wedge_is_an_edge_until_it_is_a_blade(angle, passes):
    half = 6 * np.tan(np.radians(angle / 2))
    points = [[x, y, z] for y in (0, 6) for x, z in
              ((-half, 0), (half, 0), (0, 6))]
    faces = [[0, 1, 2], [3, 5, 4], [0, 3, 4], [0, 4, 1], [1, 4, 5], [1, 5, 2],
             [2, 5, 3], [2, 3, 0]]
    wedge = pv.PolyData(np.array(points, float),
                        np.column_stack([np.full(8, 3), faces]))
    assert closure_report(wedge)['watertight']
    assert (lint(wedge, RULES)['min wall'].passed is True) is passes


# --- wires ---

@pytest.mark.parametrize('turned', [False, True])
@pytest.mark.parametrize('part,rule,ok', [
    (pin(0.8), 'unsupported wire', False), (pin(1.3), None, True),
    (bridge(0.6), 'supported wire', False), (bridge(0.9), None, True)],
    ids=['pin 0.8', 'pin 1.3', 'bridge 0.6', 'bridge 0.9'])
def test_a_wire_needs_less_when_both_ends_are_held(part, rule, ok, turned):
    report = lint(mesh_of(part, turned), RULES)
    assert not_passed(report) == ([] if ok else [rule]), str(report)


def test_a_wire_on_its_own_is_held_nowhere():
    report = lint(mesh_of(rod(0.7, 8)), RULES)
    assert not_passed(report) == ['unsupported wire']
    assert report['unsupported wire'].measured == pytest.approx(0.7, abs=0.101)


def test_a_sheet_on_its_own_is_a_wall():
    report = lint(mesh_of(block(6, 6, 0.4)), RULES)
    assert not_passed(report) == ['min wall']


# --- the other rules ---

@pytest.mark.parametrize('turned', [False, True])
def test_a_narrow_slot_fails_the_clearance(turned):
    report = lint(mesh_of(slot(0.2), turned), RULES, voxel_size=0.07)
    assert not_passed(report) == ['clearance']
    assert report['clearance'].measured == pytest.approx(0.2, abs=0.071)
    assert lint(mesh_of(slot(0.5), turned), RULES).passed


@pytest.mark.parametrize('size,fits', [
    ((19, 2, 2), True), ((2, 2, 29), True), ((19, 13, 11), True),
    ((19, 13, 13), False), ((2, 2, 31), False)])
def test_the_part_may_lie_any_way_round_in_the_box(size, fits):
    box = pv.Box((0, size[0], 0, size[1], 0, size[2])).triangulate()
    assert lint(box, RULES, voxel_size=0.3)['size'].passed is fits


def test_a_cavity_is_no_part_of_its_own():
    one = block(5, 5, 5) - block(2, 2, 2)
    assert lint(mesh_of(one), RULES)['parts'].measured == 1
    apart = [block(2, 2, 2, (x, 0, 0)) for x in (-4, 0, 4)]
    assert lint(mesh_of(apart[0] | apart[1]), RULES)['parts'].passed
    three = lint(mesh_of(apart[0] | apart[1] | apart[2]), RULES)
    assert three['parts'].measured == 3 and not_passed(three) == ['parts']


def test_a_file_that_is_too_large_fails():
    small = dataclasses.replace(RULES, max_file_mb=0.5)
    assert not_passed(lint(mesh_of(block()), small)) == ['file size']


def test_what_an_open_mesh_can_not_tell_is_left_open():
    mesh = mesh_of(block())
    holed = pv.PolyData(mesh.points, mesh.faces.reshape(-1, 4)[1:])
    report = lint(holed, RULES)
    assert report['closed'].passed is False and report['closed'].measured == 3
    for rule in ('min wall', 'supported wire', 'unsupported wire', 'clearance'):
        assert report[rule].passed is None
    assert not report.passed


def test_an_empty_part_is_refused():
    with pytest.raises(ValueError, match='empty'):
        lint(pv.PolyData(), RULES)
    with pytest.raises(ValueError, match='empty'):
        lint(block(at=(-5, 0, 0)) & block(at=(9, 0, 0)), RULES)


# --- how sure it is ---

def test_a_wall_just_under_the_limit_asks_for_a_closer_look():
    """A thickness is right to a voxel, so it can't be called a failure."""
    sheet = mesh_of(block(4, 4, 0.5))
    report = lint(sheet, RULES)
    assert report['min wall'].passed is None and not report.passed
    assert "RESULT: LOOK CLOSER (min wall)" in str(report)
    fine = lint(sheet, RULES, voxel_size=0.05)
    assert fine['min wall'].passed is False


@pytest.mark.parametrize('part', [fin(0.3), bridge(0.6), slot(0.2), block()],
                         ids=['fin', 'bridge', 'slot', 'block'])
def test_a_model_and_its_mesh_get_the_same_verdicts(part):
    assert not_passed(lint(part, RULES)) == not_passed(
        lint(mesh_of(part), RULES))


def test_a_mesh_with_points_of_its_own_per_triangle(tmp_path):
    mesh_of(fin(0.3)).save(tmp_path / 'part.stl')
    report = lint(pv.read(tmp_path / 'part.stl'), RULES)
    assert not_passed(report) == ['min wall']
    assert report['parts'].measured == 1


@pytest.mark.parametrize('n', [3, 6, 7])
def test_a_box_of_whole_voxels_is_that_many_voxels(n):
    """At any place: its faces must not run through the centres."""
    for at in (0.0, 0.05, 0.033):
        box = pv.Box((at, at + n * 0.1, 0, 0.5, 0, 0.8)).triangulate()
        V = _voxelize(box, np.full(3, 0.1))
        assert V.sum() == n * 5 * 8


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
            s.clearance, s.bbox_max, s.max_parts) == (
                0.6, 0.8, 1.0, 0.3, (89, 89, 100), 2)
    assert s.source.startswith("https://www.shapeways.com/materials/")
