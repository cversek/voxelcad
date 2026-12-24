"""Tell whether a mesh is closed, and make a closed one under a size budget.

`render_surface_mesh()` returns a closed surface, and `decimate` here keeps it
closed: the compiled kernel only takes steps that leave two triangles on every
edge.  Most tools have no such check, VTK's among them, and open a lattice now
and then.  What ruins a mesh for good is a repair tool afterwards: it drops what
it can't sort out, and on a lattice that can be nearly all of the part.  So
`watertight_to_budget` decimates once and last, hands a tool only what is open
then, which without the kernel can happen, and refuses a result that lost
material or a piece.

Why it does not sample more coarsely instead: a mesh made with a larger
mc_stride has fewer triangles and is closed too, but it is a worse part for the
same count.  A gyroid of 0.1 mm voxels at 30000 triangles was within 0.02 mm of
the full surface when decimated, and 0.05 to 0.25 mm off from mc_stride=2.
"""
import numpy as np

from voxelcad import inputs
from voxelcad.mesh_cross import cell_for, crossing_places, crossings
from voxelcad.whole_file import whole_file

#: A binary STL file: a header, then the triangles
STL_HEADER_BYTES = 84
STL_TRIANGLE_BYTES = 50
#: Budgets tried, as shares of the one asked for, where VTK decimates.  Another
#: count of triangles takes other steps, so a little less often comes out closed
#: where the first try did not.
TRIES = (1.0, 0.98, 0.95, 0.9)


class BudgetError(ValueError):
    """No closed mesh of this part was found under the budget."""


def _welded(mesh, tolerance=None):
    """The mesh with coincident points merged, and its triangles as (n, 3)
    point numbers.  Those that merging makes a line or a point are dropped."""
    mesh = mesh.triangulate()
    if mesh.n_cells == 0:
        return mesh, np.empty((0, 3), dtype=np.int64)
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    if tolerance is None and (_edges(faces, mesh.n_points)[1] == 2).all():
        # It is closed as it is.  Far from the origin a tolerance takes detail,
        # and pinches walls together
        tolerance = 0.0
    if tolerance is None:
        # Coordinates are float32 in a mesh and in an STL file: allow for the
        # rounding of one that is far from the origin
        size = mesh.length
        tolerance = max(1e-7 * size,
                        4 * np.finfo('float32').eps * np.abs(mesh.points).max())
    # float(): PyVista passes over a NumPy float32 without a word
    mesh = mesh.clean(tolerance=float(tolerance), absolute=True, lines_to_points=False,
                      polys_to_lines=False, strips_to_polys=False)
    return mesh, mesh.faces.reshape(-1, 4)[:, 1:]


def _edges(faces, n_points):
    """The edges of triangles as (3n, 2) point numbers, in the direction the
    triangle runs, and for each how many triangles use it either way."""
    runs = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]],
                      faces[:, [2, 0]]]).astype(np.int64)
    edge = np.sort(runs, axis=1)
    _, which, uses = np.unique(edge[:, 0] * (n_points + 1) + edge[:, 1],
                               return_inverse=True, return_counts=True)
    return runs, uses[which.reshape(-1)]


def _without_loose_triangles(faces, n_points):
    """Drop triangles that only hang on an edge others share, or on nothing."""
    while len(faces):
        _, uses = _edges(faces, n_points)
        uses = uses.reshape(3, -1)
        free, crowded = (uses == 1).sum(axis=0), (uses > 2).sum(axis=0)
        loose = (free == 3) | ((free == 2) & (crowded == 1))
        if not loose.any():
            break
        faces = faces[~loose]
    return faces


def _missing_triangles(faces, n_points):
    """The triangles that would fill the holes of three edges."""
    runs, uses = _edges(faces, n_points)
    after = {}
    for a, b in runs[uses == 1].tolist():
        after.setdefault(b, []).append(a)       # a hole runs the other way
    return [(a, b, c) for a in after for b in after[a]
            for c in after.get(b, ()) if a in after.get(c, ())
            and a < b and a < c]


def _collapse():
    """The compiled decimation, or None.  ENV.use_cython is about rendering:
    the rest of an export uses the kernel whenever it is there."""
    from voxelcad import _kernels
    return _kernels.collapse_edges


def decimate(mesh, reduction):
    """Remove a share of the triangles of a mesh, and leave it closed.

    With the compiled kernel a closed mesh stays closed, and keeps its pieces,
    cavities and holes, whatever the reduction.  It is as close to the full mesh
    as VTK's.  When no further triangle can go, more than asked for are left: a
    piece keeps four, and a hole or a thin bridge its own few.  Nor do triangles
    come to pass through each other: where they would, the mesh stays as fine as
    it was, and more triangles than asked for can be left.

    Without the kernel, and for a mesh that is open, VTK decimates.  Of 200
    closed gyroid parts it opened 91, mostly by single triangles too many or
    too few; what can be put right by dropping or adding just those is.

    Args:
        mesh: PyVista PolyData of triangles, closed.
        reduction: The share to remove, from 0 to less than 1.

    Returns:
        PyVista PolyData: points and triangles, without the data that came with
        the mesh.
    """
    if not 0 <= reduction < 1:
        raise ValueError(f"The share of triangles to remove is from 0 to less "
                         f"than 1, got {reduction}")
    collapse = _collapse()
    if collapse is not None and mesh.n_cells:
        welded, faces = _welded(mesh)
        _, uses = _edges(faces, welded.n_points)
        if len(faces) and (uses == 2).all():
            target = max(4, round(len(faces) * (1 - reduction)))
            return _polydata(*_collapsed(collapse, np.asarray(welded.points),
                                         faces, target, mesh.points.dtype))
    return _decimate_vtk(mesh, reduction)


#: Times to reduce a mesh again because triangles crossed
AGAIN = 14
#: Share of crossing triangles from which on the mesh is too coarse everywhere
TOO_COARSE = 0.05


def _collapsed(collapse, points, faces, target, dtype):
    """Reduce, and where triangles then cross, reduce the full mesh again.

    Where a few cross, the points around stay as they are, farther around each
    time, and after three times what is held comes on top of the target.  Where
    many do, the target was too low.  It ends at the full mesh."""
    held = np.zeros(len(points), dtype=bool)
    edge = float(np.median(np.linalg.norm(
        points[faces[:, 0]] - points[faces[:, 1]], axis=1)))
    near, wanted, holds, least, tree = 1.5 * edge, target, 0, None, None
    for left in reversed(range(AGAIN)):
        small, few = collapse(points, faces, wanted, held=held)
        small = small.astype(dtype)
        pairs = crossings(small, few, cell_for(small, few))
        if least is None or len(pairs) < least[0]:
            least = len(pairs), small, few
        if len(pairs) == 0:
            break
        if left <= 4:           # nothing helped: straight to the full mesh
            wanted = max(wanted, len(faces) * (5 - left) // 4)
        elif len(pairs) > TOO_COARSE * len(few):
            wanted = target = int(np.ceil(1.5 * max(wanted, len(few))))
        else:
            if tree is None:
                from scipy.spatial import cKDTree
                tree = cKDTree(points)
            places = np.unique(crossing_places(small, few, pairs), axis=0)
            around = tree.query_ball_point(places, near)
            held[np.concatenate(around).astype(int)] = True
            near, holds = min(1.3 * near, 2.5 * edge), holds + 1
            if holds >= 3:
                wanted = max(wanted, target + int(held[faces].all(axis=1).sum()))
    if least[0] and not len(crossings(points, faces, cell_for(points, faces))):
        inputs.warn(f"{least[0]} pairs of triangles pass through each other "
                    f"after the reduction to {len(least[2])}. Remove fewer.")
    return least[1:]


def _polydata(points, faces):
    import pyvista as pv
    return pv.PolyData(points, np.column_stack(
        [np.full(len(faces), 3), faces]))


def _decimate_vtk(mesh, reduction):
    small = mesh.decimate(reduction)
    if closure_report(small)['watertight']:
        return small
    welded, faces = _welded(small)
    kept = _without_loose_triangles(faces, welded.n_points)
    added = _missing_triangles(kept, welded.n_points)
    if len(kept) == len(faces) and not added:
        return small
    kept = np.vstack([kept, np.reshape(added, (-1, 3)).astype(kept.dtype)])
    return _polydata(welded.points, kept).clean()


def n_pieces(mesh):
    """How many closed surfaces a mesh has: its pieces and its cavities."""
    welded, faces = _welded(mesh)
    if len(faces) == 0:
        return 0
    return int(welded.connectivity()['RegionId'].max()) + 1


def _enclosed(mesh):
    """The volume of all closed surfaces of a mesh together, whichever way each
    of them is turned."""
    welded, _ = _welded(mesh)
    welded = welded.connectivity()
    faces = welded.faces.reshape(-1, 4)[:, 1:]
    points = np.asarray(welded.points, dtype=np.float64)
    a, b, c = (points[faces[:, k]] - points[0] for k in range(3))
    return np.abs(np.bincount(
        np.asarray(welded.point_data['RegionId'])[faces[:, 0]],
        np.einsum('ij,ij->i', a, np.cross(b, c)))).sum() / 6


def _winds_around(point, corners):
    """How often triangles, (n, 3, 3) corners, close around a point: 1 or 0."""
    a, b, c = np.moveaxis(corners - point, 1, 0)
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    # The solid angle of each triangle (van Oosterom and Strackee, 1983)
    size = np.einsum('ij,ij->i', a, np.cross(b, c))
    base = (la * lb * lc + np.einsum('ij,ij->i', a, b) * lc
            + np.einsum('ij,ij->i', b, c) * la
            + np.einsum('ij,ij->i', c, a) * lb)
    return round(float(np.arctan2(size, base).sum()) / (2 * np.pi))


def largest_piece(mesh):
    """The piece of a mesh that encloses the most volume, with its cavities.

    They count in: a thin shell around a loose ball is the larger piece.

    A cavity is a closed surface of its own, which faces inward.  It belongs to
    the smallest solid around it: a hollow ball that lies loose in a larger one
    goes, together with its own cavity.

    Args:
        mesh: PyVista PolyData, closed, its triangles facing outward.

    Returns:
        PyVista PolyData: the points and triangles that are kept.
    """
    welded, faces = _welded(mesh)
    if len(faces) == 0:
        return mesh
    # The labels fit the points and triangles that come with them: VTK puts
    # them in another order
    welded = welded.connectivity()
    region = np.asarray(welded.point_data['RegionId'])
    if region.max() == 0:
        return mesh
    points = np.asarray(welded.points, dtype=np.float64)
    order = np.argsort(region, kind='stable')
    starts = np.flatnonzero(np.diff(region[order], prepend=-1))
    low = np.minimum.reduceat(points[order], starts)
    high = np.maximum.reduceat(points[order], starts)
    faces = welded.faces.reshape(-1, 4)[:, 1:]
    region = region[faces[:, 0]]
    points -= points[0]
    volume = np.zeros(len(starts))
    for start in range(0, len(faces), 1 << 18):         # all at once takes 1 GB
        a, b, c = (points[faces[start:start + (1 << 18), k]] for k in range(3))
        volume += np.bincount(region[start:start + (1 << 18)], np.einsum(
            'ij,ij->i', a, np.cross(b, c)), minlength=len(volume))
    best = int(np.argmax(volume))
    solids = np.flatnonzero(volume > 0)
    solids = solids[np.argsort(volume[solids])]         # the smallest first
    _, some_face = np.unique(region, return_index=True)
    keep = [best]
    for hole in np.flatnonzero(volume < 0):
        around = solids[(low[solids] <= low[hole]).all(axis=1)
                        & (high[solids] >= high[hole]).all(axis=1)]
        point = points[faces[some_face[hole], 0]]
        # The first one that is really around it, and not only its box
        for solid in around:
            if solid == best:
                keep.append(int(hole))
            if solid == best or _winds_around(
                    point, points[faces[region == solid]]):
                break
    return _polydata(welded.points, faces[np.isin(region, keep)]).clean()


def save_stl(mesh, filename, normals=True):
    """Write a mesh to a binary STL file, each triangle as it is.

    PyVista's own save() works out which way the triangles face again, and
    around an edge with three or four of them it turns whole patches over: a
    part of 138 mm^3 was read back as 93.

    normals=False leaves the direction of each triangle at 0, 0, 0; the order
    of its corners tells it all the same.
    """
    corners = np.asarray(mesh.points, dtype='<f4')[
        mesh.triangulate().faces.reshape(-1, 4)[:, 1:]]
    triangles = np.zeros(len(corners), dtype=[
        ('normal', '<f4', 3), ('corners', '<f4', (3, 3)), ('unused', '<u2')])
    if normals:
        across = np.cross(corners[:, 1] - corners[:, 0],
                          corners[:, 2] - corners[:, 0])
        length = np.linalg.norm(across, axis=1, keepdims=True)
        triangles['normal'] = across / np.where(length > 0, length, 1)
    triangles['corners'] = corners
    with whole_file(filename) as name, open(name, 'wb') as f:
        f.write(b'VoxelCAD'.ljust(80) + np.uint32(len(corners)).tobytes())
        f.write(triangles.tobytes())


def closure_report(mesh, tolerance=None):
    """Count what keeps a mesh from being closed.

    Coincident points are merged first: a mesh read from an STL file has three
    points of its own per triangle, and each edge would look like a border.

    Args:
        mesh: PyVista PolyData.
        tolerance: Points this close, in the units of the part, are one point.
            Default: what float32 coordinates need, or only equal points where
            the triangles share their points already and are closed.

    Returns:
        dict with
        - n_points, n_faces: after merging, without triangles of no width;
        - open_edges: edges with one triangle, the border of a hole;
        - nonmanifold_edges: edges with three triangles or more;
        - watertight: True if there are triangles and neither kind of edge.
          Which way the triangles face is not looked at.
    """
    mesh, faces = _welded(mesh, tolerance)
    _, uses = _edges(faces, mesh.n_points)
    opened = int(np.count_nonzero(uses == 1))
    # Each is listed once for every triangle on it
    shared = round(float(np.sum(1.0 / uses[uses > 2])))
    return {'n_points': int(len(np.unique(faces))),
            'n_faces': int(len(faces)),
            'open_edges': opened,
            'nonmanifold_edges': shared,
            'watertight': len(faces) > 0 and opened == 0 and shared == 0}


def stl_bytes(n_triangles):
    """Size of a binary STL file with this many triangles."""
    return STL_HEADER_BYTES + STL_TRIANGLE_BYTES * int(n_triangles)


def _budget(target_tris, max_mb):
    """The most triangles both limits allow."""
    if target_tris is None and max_mb is None:
        raise ValueError("Give a budget: target_tris, max_mb or both")
    limits = []
    if target_tris is not None:
        limits.append(int(target_tris))
    if max_mb is not None:
        limits.append(int((max_mb * 1e6 - STL_HEADER_BYTES)
                          // STL_TRIANGLE_BYTES))
    if min(limits) < 4:
        raise ValueError(f"A closed mesh has 4 triangles or more; the budget "
                         f"allows {max(min(limits), 0)}")
    return min(limits)


def _light_repair(mesh):
    """One pass of pymeshfix, or None where it is not installed."""
    try:
        import pymeshfix
    except ImportError:
        return None
    mesh, faces = _welded(mesh)
    # It keeps the largest piece only, unless told otherwise
    points, faces = pymeshfix.clean_from_arrays(
        np.asarray(mesh.points, dtype='float64'), faces.astype('int32'),
        remove_smallest_components=False)
    return _polydata(points, faces) if len(faces) else None


def watertight_to_budget(model, target_tris=None, max_mb=None, repair=True,
                         max_volume_change=0.02, same_pieces=True,
                         **render_options):
    """Closed mesh of a part with no more triangles than a budget allows.

    Args:
        model: VoxelModel, or a finished mesh (PyVista PolyData), which is
            left as it is.
        target_tris: The most triangles.
        max_mb: The largest binary STL file, in MB of 1000000 bytes, as print
            services and file managers count.  With target_tris, the tighter
            of the two holds.
        repair: Where `decimate` could not close the mesh, try one pass of
            pymeshfix, if it is installed (pip install pymeshfix).
        max_volume_change: The largest change of the enclosed volume, as a
            share of the full mesh, that still counts as the same part.
        same_pieces: Refuse a mesh that lost a piece or a cavity, or fell apart.
            Small ones hardly change the volume.
        render_options: For the render_surface_mesh() of a model, such as
            mc_stride or only_largest_component.

    Returns:
        PyVista PolyData, watertight by `closure_report`.  Save it with
        `.save("part.stl")`.

    Raises:
        BudgetError: No closed mesh that keeps the volume and the pieces was
            found; the message says what came out.
    """
    if 'target_reduction' in render_options:
        raise ValueError("target_reduction follows from the budget here; "
                         "leave it out")
    budget = _budget(target_tris, max_mb)
    if hasattr(model, 'render_surface_mesh'):
        full = model.render_surface_mesh(**render_options)
    elif render_options:
        raise TypeError(f"A mesh is not rendered again: leave out "
                        f"{', '.join(sorted(render_options))}")
    else:
        # From an STL file it has points of its own per triangle, and
        # decimation would keep every edge as a border
        full, _ = _welded(model)
    if full.n_cells == 0:
        raise BudgetError("The surface of this part is empty")
    report = closure_report(full)
    if not report['watertight']:
        raise BudgetError(f"The surface is not closed before decimation: "
                          f"{_said(report)}")
    if full.n_cells <= budget:
        return full.copy()
    volume = _enclosed(full)
    pieces = n_pieces(full) if same_pieces else None

    def fault(mesh):
        """Why this mesh won't do, or an empty string."""
        report = closure_report(mesh)
        change = _enclosed(mesh) / volume - 1
        if not report['watertight']:
            return _said(report)
        if mesh.n_cells > budget:
            return f"{mesh.n_cells} triangles"
        if abs(change) > max_volume_change:
            return f"{100 * abs(change):.3g}% of the volume " + (
                "gained" if change > 0 else "lost")
        if same_pieces and n_pieces(mesh) != pieces:
            return (f"{n_pieces(mesh)} pieces and cavities instead of "
                    f"{pieces}")
        return ''

    first, torn, faults = None, True, []
    for share in TRIES:
        wanted = max(4, int(budget * share))
        mesh = decimate(full, 1 - wanted / full.n_cells)
        why = fault(mesh)
        if not why:
            return mesh
        first = mesh if first is None else first
        faults.append(f"decimated to {mesh.n_cells}: {why}")
        torn = not closure_report(mesh)['watertight']
        if not torn:
            break           # closed, but too little left: less won't help
    if repair and torn:
        mesh = _light_repair(first)
        if mesh is None:
            faults.append("not repaired: pymeshfix is not installed "
                          "(pip install pymeshfix)")
        else:
            why = fault(mesh)
            if not why:
                return mesh
            faults.append(f"repaired: {why}")
    raise BudgetError(
        f"No closed mesh of this part was found under {budget} triangles "
        f"(the full one has {full.n_cells}). " + "; ".join(faults) + ". Allow "
        "more triangles, or raise max_volume_change if the part may change "
        "that much.")


def _said(report):
    return (f"{report['open_edges']} open and {report['nonmanifold_edges']} "
            f"non-manifold edges")
