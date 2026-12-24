"""lint() on solids drawn by hand, each with one thin place whose width is known.

The thinnest place lies far from the middle of any triangle: where two creases
cross, on the line between two notches, under the point of a drill.  A part
that is held together there must never pass.
"""
import numpy as np
import pytest
import pyvista as pv

from voxelcad.mfg import SHAPEWAYS_STERLING_SILVER, lint

LEFT = [0.002, 0.1]                     # mm of material; the rule asks for 0.6


def _solid(points, triangles):
    """A closed mesh: the triangles turned so that neighbours agree, and out."""
    faces, sides = [tuple(t) for t in triangles], {}

    def edges(t):
        return (t[0], t[1]), (t[1], t[2]), (t[2], t[0])
    for i, t in enumerate(faces):
        for e in edges(t):
            sides.setdefault(frozenset(e), []).append(i)
    assert all(len(s) == 2 for s in sides.values()), "the drawing is not closed"
    done, todo = {0}, [0]
    while todo:
        i = todo.pop()
        for e in edges(faces[i]):
            for j in sides[frozenset(e)]:
                if j not in done:
                    if e in edges(faces[j]):
                        faces[j] = faces[j][::-1]
                    done.add(j)
                    todo.append(j)
    p, f = np.asarray(points, float), np.asarray(faces)
    a, b, c = (p[f[:, k]] for k in range(3))
    if np.einsum('ij,ij->', a, np.cross(b, c)) < 0:
        f = f[:, ::-1]
    return pv.PolyData(p, np.column_stack([np.full(len(f), 3), f]).ravel())


def _crossed_grooves(slope, left, x, y, length=40.0, width=30.0, thick=4.0):
    """A plate, a V groove along x on top and one along y below; `left` mm
    between them where they cross, at (x, y)."""
    deep = (thick - left) / 2
    half = deep / np.tan(np.radians(slope))
    top = [(0, thick), (y - half, thick), (y, thick - deep), (y + half, thick),
           (width, thick)]
    low = [(0, 0), (x - half, 0), (x, deep), (x + half, 0), (length, 0)]
    p = ([(0, v, z) for v, z in top] + [(length, v, z) for v, z in top]
         + [(u, 0, z) for u, z in low] + [(u, width, z) for u, z in low])
    f = []
    for i in range(4):
        f += [(i, i + 5, i + 6), (i, i + 6, i + 1),
              (10 + i, 16 + i, 15 + i), (10 + i, 11 + i, 16 + i)]
    # The four sides, as fans from the lowest point of their groove
    for tip, ring in ((2, (1, 0, 10, 15, 4, 3)), (7, (6, 5, 14, 19, 9, 8)),
                      (12, (11, 10, 0, 5, 14, 13)),
                      (17, (16, 15, 4, 9, 19, 18))):
        f += [(tip, a, b) for a, b in zip(ring, ring[1:])]
    return _solid(p, f)


def _notched_bar(angle, left, thick=5.0, depth=25.0):
    """A bar with two V notches that point at each other."""
    deep = (thick - left) / 2
    half = deep * np.tan(np.radians(angle / 2))
    ring = [(0, 0), (17 - half, 0), (17, deep), (17 + half, 0), (40, 0),
            (40, thick), (17 + half, thick), (17, thick - deep),
            (17 - half, thick), (0, thick)]
    caps = [(0, 1, 2), (0, 2, 7), (0, 7, 9), (7, 8, 9),
            (2, 3, 4), (2, 4, 5), (2, 5, 7), (5, 6, 7)]
    n = len(ring)
    p = [(x, y, z) for z in (0.0, depth) for x, y in ring]
    f = caps + [tuple(i + n for i in t) for t in caps]
    for i in range(n):
        j = (i + 1) % n
        f += [(i, j, j + n), (i, j + n, i + n)]
    return _solid(p, f)


def _drilled(sides, point, left, hole=3.0, outer=12.0, high=10.0):
    """A disc with a blind hole, whose drill point of `point` degrees ends
    `left` mm above the bottom. No corner of the mesh lies below it."""
    turn = 2 * np.pi * np.arange(sides) / sides
    wall_end = left + hole / np.tan(np.radians(point / 2))
    p = [(r * np.cos(a), r * np.sin(a), z)
         for r, z in ((outer, 0), (outer, high), (hole, high),
                      (hole, wall_end)) for a in turn] + [(0, 0, left)]
    f = [(0, i, i + 1) for i in range(1, sides - 1)]
    for i in range(sides):
        j = (i + 1) % sides
        for a in (0, sides, 2 * sides):
            b = a + sides
            f += [(a + i, a + j, b + j), (a + i, b + j, b + i)]
        f.append((3 * sides + i, 3 * sides + j, 4 * sides))
    return _solid(p, f)


def _fails(mesh, left):
    report = lint(mesh, SHAPEWAYS_STERLING_SILVER)
    for rule in ("closed", "shells"):
        assert report[rule].passed, report
    assert "FAIL" in str(report["min wall"]), report
    assert report["min wall"].measured == pytest.approx(left, abs=0.005)
    assert not report.passed


@pytest.mark.parametrize("left", LEFT)
@pytest.mark.parametrize("slope", [20, 60])
@pytest.mark.parametrize("at", [(20.0, 15.0), (13.7, 11.9)],
                         ids=['middle', 'aside'])
def test_where_two_grooves_cross(slope, at, left):
    _fails(_crossed_grooves(slope, left, *at), left)


@pytest.mark.parametrize("left", LEFT)
@pytest.mark.parametrize("angle", [30, 90])
def test_between_two_notches(angle, left):
    _fails(_notched_bar(angle, left), left)


@pytest.mark.parametrize("left", LEFT)
@pytest.mark.parametrize("point", [90, 135])
@pytest.mark.parametrize("sides", [6, 24])
def test_under_the_point_of_a_drill(sides, point, left):
    _fails(_drilled(sides, point, left), left)


def test_the_same_parts_pass_when_they_are_thick_enough():
    for mesh in (_crossed_grooves(40, 1.5, 13.7, 11.9), _notched_bar(60, 1.5),
                 _drilled(24, 118, 1.5)):
        report = lint(mesh, SHAPEWAYS_STERLING_SILVER)
        assert report["min wall"].passed, report
