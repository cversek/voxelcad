"""Turn a closed surface into voxels: a voxel is filled when its center is inside.

A ray runs along x through each row of voxel centers.  Where it goes in through
the surface the count of solids it is in goes up by one, where it comes out it
goes down, and a voxel is filled while the count is above zero.  So a cavity
stays empty, and solids that overlap are one.

No ray slips through between two triangles.  A slice at one z cuts a triangle
along a line between two of its edges, and the end of that line is worked out
from the edge alone, its lower point first.  The two triangles on an edge get
the same number to the last bit, and one of them starts where the other ends.

A wall that lies on voxel centers would be decided anew by rounding for each
voxel, for the points of one wall differ in their last digits.  So the whole
surface is moved by a hair, more than those digits, and all of the wall falls to
the same side.  Moved as one, it stays closed.
"""
import numpy as np

from voxelcad import inputs
from voxelcad.mesh_3mf import _sharing_points
from voxelcad.mesh_repair import _said

#: The most voxels, and the most crossings of rows and triangles, worked on at
#: a time
CELLS = 1 << 25
CROSSINGS = 1 << 22

#: How far the surface is moved, in voxels: along x, y and z by different
#: amounts, so that walls at 45 degrees move too
NUDGE = np.array([1.0, 0.62, 0.25]) / 256


def _spread(count):
    """For counts [2, 0, 3]: whose each one is, [0, 0, 2, 2, 2], and which of
    its own, [0, 1, 0, 1, 2]."""
    whose = np.repeat(np.arange(len(count)), count)
    start = np.cumsum(count) - count
    return whose, np.arange(len(whose)) - start[whose]


def _blocks(count):
    """Cut a list of counts in pieces of about CROSSINGS."""
    total = np.cumsum(count)
    if len(total) == 0 or total[-1] <= CROSSINGS:
        return [slice(0, len(count))]
    cuts = np.searchsorted(total, np.arange(CROSSINGS, total[-1], CROSSINGS))
    cuts = np.unique(np.concatenate([[0], cuts + 1, [len(count)]]))
    return [slice(a, b) for a, b in zip(cuts[:-1], cuts[1:])]


def _cut_edges(points, a, b, k):
    """Where the edges from a to b pass height k: y, x, and whether upward.

    The point with the smaller z comes first, whichever way the triangle runs.
    """
    up = points[a, 2] <= k
    low, high = np.where(up, a, b), np.where(up, b, a)
    share = (k - points[low, 2]) / (points[high, 2] - points[low, 2])
    y = points[low, 1] + share * (points[high, 1] - points[low, 1])
    x = points[low, 0] + share * (points[high, 0] - points[low, 0])
    return y, x, up


def _fill_slab(points, faces, first, last, shape, out):
    """Count into out, of shape (last - first, ny, nx + 1), what the triangles
    change: out[z, y, x] is added from voxel x on."""
    nx, ny = shape[:2]
    # A triangle is cut at height k when one point is at or under it and one
    # is above: so an edge is passed by both its triangles or by neither
    z = points[faces, 2]
    lowest = np.maximum(np.ceil(z.min(axis=1)), first).astype(np.int64)
    highest = np.minimum(np.ceil(z.max(axis=1)), last).astype(np.int64)
    there = np.flatnonzero(highest > lowest)
    count = (highest - lowest)[there]
    for block in _blocks(count):
        whose, step = _spread(count[block])
        face = there[block][whose]
        k = lowest[face] + step
        corner = faces[face]
        under = points[corner, 2] <= k[:, None]
        # Two of the three edges are passed, one upward and one downward
        passed = under != np.roll(under, -1, axis=1)
        rows = np.arange(len(face))
        up_at = np.argmax(passed & under, axis=1)
        down_at = np.argmax(passed & ~under, axis=1)
        y_up, x_up, _ = _cut_edges(points, corner[rows, up_at],
                                   corner[rows, (up_at + 1) % 3], k)
        y_down, x_down, _ = _cut_edges(points, corner[rows, down_at],
                                       corner[rows, (down_at + 1) % 3], k)
        start = np.clip(np.ceil(np.minimum(y_up, y_down)), 0, ny).astype(int)
        end = np.clip(np.ceil(np.maximum(y_up, y_down)), 0, ny).astype(int)
        wide = end - start
        # Looking along x with z up, y grows to the left. A triangle that runs
        # up on the right and down on the left faces us: the ray goes in
        sign = np.where(y_up < y_down, 1, -1)
        for part in _blocks(wide):
            which, along = _spread(wide[part])
            which = np.arange(len(wide))[part][which]
            j = start[which] + along
            share = (j - y_up[which]) / (y_down[which] - y_up[which])
            x = x_up[which] + share * (x_down[which] - x_up[which])
            i = np.clip(np.ceil(x), 0, nx).astype(np.int64)
            at = ((k[which] - first) * ny + j) * (nx + 1) + i
            np.add.at(out.reshape(-1), at, sign[which])


def fill(mesh, grid):
    """The voxels of a grid whose centers are inside a closed mesh.

    Args:
        mesh: PyVista PolyData, closed. Which way it is turned does not matter.
        grid: VoxelGrid.

    Returns:
        The packed bits of the voxels, as VoxelModel keeps them.
    """
    if mesh.n_cells == 0:
        raise ValueError("The mesh has no triangles")
    if not np.isfinite(mesh.points).all():
        raise ValueError("Every point of the mesh must be finite; this one "
                         "has nan or infinite coordinates")
    mesh, faces, report = _sharing_points(mesh)
    if report is not None and (report['open_edges'] or not len(faces)):
        raise ValueError(f"The mesh is not closed, so it has no inside: "
                         f"{_said(report)}")
    nx, ny, nz = shape = tuple(int(n) for n in grid.res_vector)
    low = np.array([grid.xlim[0], grid.ylim[0], grid.zlim[0]], dtype=float)
    size = grid.compute_size_vector() / np.array(shape)
    # In voxels, with their centers at whole numbers
    points = np.asarray(mesh.points, dtype=float)
    # Far from the origin the last digit of a point is a larger step
    known = np.float32 if (points == points.astype(np.float32)).all() else float
    digit = float(np.spacing(known(np.abs(points).max())))
    nudge = NUDGE * max(1, 5000 * (digit / size).max())
    if nudge.max() > 0.5:
        inputs.warn(
            f"So far from the origin the points of this mesh are known to "
            f"{digit:.2g} only, in single precision, and the part can lie "
            f"{nudge.max():.1f} voxels off. Move the mesh near the origin first.")
    points = (points - low) / size - 0.5 - nudge
    middle = points.mean(axis=0)
    corners = points[faces] - middle
    if np.einsum('ij,ij->', corners[:, 0],
                 np.cross(corners[:, 1], corners[:, 2])) < 0:
        faces = faces[:, ::-1]
    del corners
    # Whole bytes of the packed bits: 8 slices, or a multiple
    thick = 8 * max(1, CELLS // (8 * (nx + 1) * ny))
    packed, filled, below, ends = [], 0, 0, False
    for first in range(0, nz, thick):
        last = min(first + thick, nz)
        out = np.zeros((last - first, ny, nx + 1), dtype=np.int32)
        _fill_slab(points, faces, first, last, shape, out)
        inside = np.cumsum(out, axis=2, out=out)
        ends = ends or bool(inside[:, :, -1].any())
        filled += np.count_nonzero(inside > 0)
        below += np.count_nonzero(inside < 0)
        packed.append(np.packbits(inside[:, :, :-1] > 0, bitorder='big'))
    # Less than no solid at all: a body that is turned the other way. A few
    # voxels of it are only a cavity that touches the outside
    if ends or below > 1e-3 * filled:
        raise ValueError(
            "The triangles of the mesh don't agree which side is outside. "
            "mesh.compute_normals(auto_orient_normals=True) may put that "
            "right")
    return np.concatenate(packed)
