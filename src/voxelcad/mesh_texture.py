"""Texture a surface by moving the points of its mesh.

Fine texture made as voxels, by a union with small solids, seldom survives
meshing: what is only a few voxels wide comes out as lace.  Here the finished
mesh keeps its triangles and each point moves along its normal, by a height
read from a repeating pattern of flat facets.  No triangle is added or lost,
so a closed mesh stays closed, whatever the pattern.

Texture last but for decimation: flat facets decimate well.  PyVista's own
decimation can open a few edges, so use
`voxelcad.mesh_repair.watertight_to_budget`, which takes the finished mesh.

Where two parts of a surface lie closer than the heights, as in an inner corner,
a gap or a thin wall, the relief is made lower so that they don't cross.  So it
is at a sharp edge, where the triangles of its two sides would pass through each
other.
"""
import warnings
from typing import NamedTuple

import numpy as np

from voxelcad.mesh_cross import crossings
from voxelcad.mesh_repair import _welded

#: A facet needs about this many edges across a period to come out
EDGES_PER_PERIOD = 4
#: Times that the relief in an inner corner is eased; a dozen are enough
MOST_EASING = 60
#: Share of the way to the middle between two sides that a point may move
ROOM = 0.9
#: Times that a ball is made smaller to find that middle; ten are enough
MOST_BALLS = 40
#: Points whose normals differ by less than this cosine (26 degrees) are on
#: one side of the part
ONE_SIDE = 0.9
#: Share of the relief that may be eased without a word
MUCH_EASED = 0.05


class Tier(NamedTuple):
    """One layer of texture.  Lengths are in the units of the part.

    period: the distance after which the pattern repeats.
    amplitude: the height of a peak over the untextured surface.
    phase: shift of the pattern, as a fraction of a period: 1 is the same as 0.
        A tier of half the period has a peak on the middle of each facet of the
        coarser one at phase 0, with 'cube_corner' and 'octahedron'.  With
        'pyramid' no phase puts one on every facet.
    sign: +1 raises the pattern out of the surface, -1 cuts it in.
    """
    period: float
    amplitude: float
    phase: float = 0.0
    sign: int = 1


def _wave(u):
    """Straight up and down between 0 at whole numbers and 1 half-way."""
    return 1.0 - np.abs(2.0 * (u - np.floor(u)) - 1.0)


def _pyramid(u, v):
    """Square pyramids side by side."""
    return np.minimum(_wave(u), _wave(v))


def _octahedron(u, v):
    """Peaks and pits by turns, like the upper half of packed octahedra."""
    return 0.5 * (_wave(u) + _wave(v))


def _cube_corner(u, v):
    """The corners of stacked cubes seen along their diagonal.

    Like corners lie one period apart, in rows 60 degrees to each other.  The
    faces are at right angles, as in real cubes, when the amplitude is 0.816
    of the period.

    The cube coordinates of a point in the plane sum to zero.  Along the
    diagonal all three grow alike, and the stack ends where their whole parts
    sum to zero too: after as many steps up as the fractions sum to.
    """
    a = 2.0 * u / 3.0 ** 0.5
    part = np.stack([a, v - 0.5 * a, -v - 0.5 * a])
    part = part - np.floor(part)
    steps = np.rint(part.sum(axis=0)).astype(int) % 3
    left = np.sort(1.0 - part, axis=0)
    height = np.where(steps == 0, 0.0, np.take_along_axis(
        left, np.maximum(steps - 1, 0)[None], axis=0)[0])
    return 1.5 * height             # the highest is 2/3


PRIMITIVES = {'cube_corner': _cube_corner, 'pyramid': _pyramid,
              'octahedron': _octahedron}
#: The way that a phase of 1 shifts each pattern: onto itself.  Rows of cube
#: corners lie 60 degrees apart, so that is not one period along each axis.
_WHOLE_SHIFT = {'cube_corner': (0.75 ** 0.5, 1.5)}


def _across(points, faces):
    """Normals of the triangles, twice as long as their area."""
    a, b, c = (points[faces[:, k]] for k in range(3))
    return np.cross(b - a, c - a)


def _point_normals(points, faces):
    """Unit normals of the points, each triangle counting by its area."""
    across = _across(points, faces)
    normals = np.zeros_like(points)
    for k in range(3):
        np.add.at(normals, faces[:, k], across)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.where(length == 0, 1.0, length)


def _height(points, normals, tier, primitive):
    """Height of the pattern at each point, 0 to the amplitude.

    The pattern is flat, so it is laid on the surface along each of the three
    axes, and the three are mixed by how squarely the surface faces the axis.
    """
    if not tier.period > 0:
        raise ValueError(f"The period must be positive, not {tier.period}")
    if not 0 <= tier.amplitude < np.inf:
        raise ValueError(f"The amplitude must be a number and not negative "
                         f"({tier.amplitude}); sign=-1 cuts the pattern in")
    if not np.isfinite(tier.phase):
        raise ValueError(f"The phase must be a number, not {tier.phase}")
    if tier.sign not in (1, -1):
        raise ValueError(f"The sign is +1 or -1, not {tier.sign}")
    pattern = PRIMITIVES[primitive]
    right, up = (tier.phase * s for s in _WHOLE_SHIFT.get(primitive, (1, 1)))
    at = points / tier.period
    share = normals ** 8
    share = share / np.maximum(share.sum(axis=1, keepdims=True), 1e-300)
    height = sum(share[:, k] * pattern(at[:, (k + 1) % 3] + right,
                                    at[:, (k + 2) % 3] + up)
                 for k in range(3))
    return tier.amplitude * height


class _Neighbours:
    """The mean of a value over the neighbours of each point."""

    def __init__(self, n_points, faces):
        one, other = faces.ravel(), np.roll(faces, -1, axis=1).ravel()
        self.one, self.other = np.append(one, other), np.append(other, one)
        self.n = n_points
        self.count = np.maximum(np.bincount(self.one, minlength=n_points), 1)

    def mean(self, value):
        return np.bincount(self.one, value[self.other],
                           minlength=self.n) / self.count


def _calm(normals, neighbours, times=10):
    """Normals averaged with those around.

    On a round part from voxels they are off by up to 20 degrees, one this way
    and the next that way.  Along such normals a high relief runs into itself.
    """
    for _ in range(times):
        normals = normals + np.stack(
            [neighbours.mean(normals[:, k]) for k in range(3)], axis=1)
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = normals / np.where(length == 0, 1.0, length)
    return normals


def _kept_apart(points, normals, move):
    """The moves, made smaller where they would reach another side of the part.

    The largest ball that touches the surface at a point, on the side it moves
    to, and holds no point of another side has its middle half-way between the
    two.  Neither side can cross the other if both stay short of that.

    Points around that face the same way don't count: they are the same side,
    and rough as a mesh from voxels is, they would leave room for no ball.
    """
    from scipy.spatial import cKDTree
    most = 1.01 * np.abs(move).max(initial=0) / ROOM
    todo = np.flatnonzero(move)
    if not len(todo):
        return move
    tree = cKDTree(points)
    room = np.full(len(points), most)
    for _ in range(MOST_BALLS):
        way = normals[todo] * np.sign(move[todo, None])
        far, near = tree.query(points[todo] + way * room[todo, None])
        to = points[near] - points[todo]
        ahead = np.einsum('ij,ij->i', to, way)
        alike = np.einsum('ij,ij->i', normals[near], normals[todo])
        inside = (alike < ONE_SIDE) & (ahead > 0) & (
            far < room[todo] * (1 - 1e-6))
        if not inside.any():
            break
        todo, to, ahead = todo[inside], to[inside], ahead[inside]
        # The ball through that point which still touches the surface here
        room[todo] = np.einsum('ij,ij->i', to, to) / (2 * ahead)
    return np.sign(move) * np.minimum(np.abs(move), ROOM * room)


def _eased(points, faces, normals, move, neighbours):
    """The moves, made smaller where a triangle would turn over, or come to pass
    through another.

    That happens on one side of a part, where the normals run together or the
    relief is steep, and at sharp edges.  The points around are eased by half
    as much or less, or those between would stand out as spikes.
    """
    if not len(faces) or not move.any():
        return move
    before = _across(points, faces)
    size = np.linalg.norm(before, axis=1)
    wide = size > 1e-3 * np.median(size)
    cell = 1.5 * np.sqrt(size.mean())
    crossed = None                      # pairs that cross in the mesh given
    changed = np.ones(len(faces), dtype=bool)       # since pairs were sought
    least = 0.02 * np.abs(move)
    move = move.copy()
    for _ in range(MOST_EASING):
        moved = points + move[:, None] * normals
        bad = wide & (np.einsum('ij,ij->i', before, _across(moved, faces)) < 0)
        if not bad.any():
            pairs = crossings(moved, faces, cell, changed=changed)
            changed[:] = False
            if len(pairs) and crossed is None:
                crossed = crossings(points, faces, cell) @ [len(faces), 1]
            if len(pairs):
                pairs = pairs[~np.isin(pairs @ [len(faces), 1], crossed)]
            if not len(pairs):
                break
            bad[pairs] = True
        ease = np.zeros(len(points))
        ease[faces[bad]] = 1.0
        ease = np.maximum(ease, neighbours.mean(ease))
        changed |= (ease[faces] > 0).any(axis=1)
        move *= 1.0 - 0.3 * ease
        move[np.abs(move) < least] = 0.0    # or rounding would decide
    return move


def displace_texture(mesh, tiers, primitive="cube_corner", in_place=False):
    """Move the points of a mesh along its normals by a pattern of facets.

    Args:
        mesh: PyVista PolyData, such as render_surface_mesh() returns.  Its
            triangles stay the same, and it stays closed if it is.
        tiers: One Tier or several; their heights add up.
        primitive: 'cube_corner', 'pyramid' or 'octahedron' (peaks and pits by
            turns).
        in_place: Change `mesh` itself and return it.  A model keeps the mesh
            that render_surface_mesh() returns, for its next export: ask for
            one with cache=False before changing it.

    Returns:
        PyVista PolyData with the same points in the same order, moved, and
        the data that came with the mesh, except its normals, which are not
        those of the new surface.  No point moves further than the sum
        of the amplitudes.  Points move less where they would reach another
        side of the part, as in inner corners, gaps and thin walls, or where a
        triangle would turn over.

    Warns:
        UserWarning if much of the relief had to be eased, or if the triangles
        are too large for a period: the facets then come out blurred or as a
        pattern of their own.  Render the mesh from smaller voxels, and
        decimate after texturing, not before.
    """
    if primitive not in PRIMITIVES:
        raise ValueError(f"Unknown primitive {primitive!r}. Use "
                         f"{', '.join(map(repr, sorted(PRIMITIVES)))}.")
    if isinstance(tiers, tuple) and tiers and np.isscalar(tiers[0]):
        tiers = [tiers]                     # one Tier, or a tuple like one
    tiers = [Tier(*t) for t in tiers]
    result = mesh.triangulate().copy()      # which shares its points else
    # Points that coincide must move together, or the surface tears: find the
    # moves on a mesh where they are one point
    marked = result.copy()
    marked.clear_data()
    marked.cell_data['number'] = np.arange(marked.n_cells)
    welded, faces = _welded(marked)
    points = np.asarray(welded.points, dtype=np.float64)
    neighbours = _Neighbours(len(points), faces)
    normals = _calm(_point_normals(points, faces), neighbours)
    move = np.zeros(len(points))
    for tier in tiers:
        move += tier.sign * _height(points, normals, tier, primitive)
    wanted = np.abs(move).sum()
    move = _kept_apart(points, normals, move)
    move = _eased(points, faces, normals, move, neighbours)
    if np.abs(move).sum() < (1 - MUCH_EASED) * wanted:
        warnings.warn(
            f"The relief is too high for this part: "
            f"{1 - np.abs(move).sum() / wanted:.0%} of it had to go where its "
            f"sides would pass through each other. Use a smaller amplitude.",
            stacklevel=2)
    if len(faces) and tiers:
        edge = np.median(np.linalg.norm(
            points[faces[:, 0]] - points[faces[:, 1]], axis=1))
        finest = min(tier.period for tier in tiers)
        # The edges of a mesh from voxels of 0.1 are 0.1 to 0.105 long: four
        # voxels to a period are enough, whatever the shape
        if edge * EDGES_PER_PERIOD > 1.1 * finest:
            warnings.warn(
                f"The triangles are too large for this texture: a period of "
                f"{finest:g} is {finest / edge:.1f} of their edges, and "
                f"facets need {EDGES_PER_PERIOD} or more. Use a smaller "
                f"voxel_size, or a longer period.", stacklevel=2)
    if len(faces):
        # Back to the points of the mesh given, through the triangles that
        # merging left, which keep the order of their corners
        given = result.faces.reshape(-1, 4)[welded.cell_data['number'], 1:]
        moved = np.array(result.points, dtype=np.float64)
        moved[given] = (points + move[:, None] * normals)[faces]
        result.points = moved.astype(result.points.dtype)
        for data in (result.point_data, result.cell_data):
            if data.active_normals_name:
                del data[data.active_normals_name]
    if in_place:
        mesh.copy_from(result)
        return mesh
    return result
