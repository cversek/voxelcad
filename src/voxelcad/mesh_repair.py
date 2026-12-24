"""Tell whether a mesh is closed, and make a closed one under a size budget.

`render_surface_mesh()` returns a closed surface.  What opens it is decimation,
now and then, by a few edges; and what ruins it is a repair: a repair tool
drops what it can't sort out, and on a lattice that can be nearly all of the
part.  So `watertight_to_budget` decimates once and last, repairs only what
that opened, and refuses a result that lost material.

Why it does not sample more coarsely instead: a mesh made with a larger
mc_stride has fewer triangles and is closed too, but it is a worse part for the
same count.  A gyroid of 0.1 mm voxels at 30000 triangles was within 0.02 mm of
the full surface when decimated, and 0.05 to 0.25 mm off from mc_stride=2.
"""
import numpy as np

#: A binary STL file: a header, then the triangles
STL_HEADER_BYTES = 84
STL_TRIANGLE_BYTES = 50
#: Budgets tried, as shares of the one asked for.  Another count of triangles
#: takes other steps, so a little less often comes out closed where the first
#: try did not.
TRIES = (1.0, 0.98, 0.95, 0.9)


class BudgetError(ValueError):
    """No closed mesh of this part was found under the budget."""


def _welded(mesh, tolerance=None):
    """The mesh with coincident points merged, and its triangles as (n, 3)
    point numbers.  Those that merging makes a line or a point are dropped."""
    mesh = mesh.triangulate()
    if mesh.n_cells == 0:
        return mesh, np.empty((0, 3), dtype=np.int64)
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


def closure_report(mesh, tolerance=None):
    """Count what keeps a mesh from being closed.

    Coincident points are merged first: a mesh read from an STL file has three
    points of its own per triangle, and each edge would look like a border.

    Args:
        mesh: PyVista PolyData.
        tolerance: Points this close, in the units of the part, are one point.
            Default: what float32 coordinates need.

    Returns:
        dict with
        - n_points, n_faces: after merging, without triangles of no width;
        - open_edges: edges with one triangle, the border of a hole;
        - nonmanifold_edges: edges with three triangles or more;
        - watertight: True if there are triangles and neither kind of edge.
          Which way the triangles face is not looked at.
    """
    mesh, faces = _welded(mesh, tolerance)
    edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]],
                               faces[:, [2, 0]]]), axis=1).astype(np.int64)
    _, uses = np.unique(edges[:, 0] * (mesh.n_points + 1) + edges[:, 1],
                        return_counts=True)
    opened = int(np.count_nonzero(uses == 1))
    shared = int(np.count_nonzero(uses > 2))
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
    import pyvista as pv
    mesh, faces = _welded(mesh)
    points, faces = pymeshfix.clean_from_arrays(
        np.asarray(mesh.points, dtype='float64'), faces.astype('int32'))
    if len(faces) == 0:
        return None
    return pv.PolyData(
        points, np.column_stack([np.full(len(faces), 3), faces]))


def watertight_to_budget(model, target_tris=None, max_mb=None, repair=True,
                         max_volume_change=0.02, **render_options):
    """Closed mesh of a part with no more triangles than a budget allows.

    Args:
        model: VoxelModel, or a finished mesh (PyVista PolyData), which is
            left as it is.
        target_tris: The most triangles.
        max_mb: The largest binary STL file, in MB of 1000000 bytes, as print
            services and file managers count.  With target_tris, the tighter
            of the two holds.
        repair: Close what decimation opened with one pass of pymeshfix, if it
            is installed (pip install pymeshfix).
        max_volume_change: The largest change of the enclosed volume, as a
            share of the full mesh, that still counts as the same part.
        render_options: For the render_surface_mesh() of a model, such as
            mc_stride or only_largest_component.

    Returns:
        PyVista PolyData, watertight by `closure_report`.  Save it with
        `.save("part.stl")`.

    Raises:
        BudgetError: No closed mesh that keeps the volume was found; the
            message says what came out.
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
    volume = full.volume

    def fault(mesh):
        """Why this mesh won't do, or an empty string."""
        report = closure_report(mesh)
        change = mesh.volume / volume - 1
        if not report['watertight']:
            return _said(report)
        if mesh.n_cells > budget:
            return f"{mesh.n_cells} triangles"
        if abs(change) > max_volume_change:
            return f"{100 * abs(change):.3g}% of the volume " + (
                "gained" if change > 0 else "lost")
        return ''

    first, torn, faults = None, True, []
    for share in TRIES:
        wanted = max(4, int(budget * share))
        mesh = full.decimate(1 - wanted / full.n_cells)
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
