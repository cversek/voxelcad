"""Compare an exported mesh with the filled voxels it was made from.

The mesh is sampled every `mc_stride` voxels and smoothed, so a wall of a few
voxels can vanish or come out as lace.  Two numbers show it, and the kernels
collect both while they mesh:

- the mesh volume against the volume of the filled voxels: a part that is
  mostly thin walls;
- the lost voxels, filled voxels with no mesh in their own cell of the
  sampling grid or in a cell next to it: a thin wall anywhere, also on a big
  solid whose total volume hardly changes.  A sharp edge loses a few along its
  length and a wall many in one place, so the fullest block of 8 x 8 x 8 cells
  decides, not the total.

Gaps are counted the same way, from the other side:

- the closed voxels, empty voxels with no sample outside the mesh near them: a
  narrow slot or hole that filled up;
- the sealed hollows, hollows of the mesh that are open to the outside in the
  voxels: a channel that lost its ends or its necks.  Small hollows are counted
  in cells of the sampling grid, and those that are closed in the voxels as
  well were made on purpose.

What none of them sees, on a big solid:

- low raised features.  At the default stride, ribs and letters one or two
  voxels wide and up to four high can vanish in silence, and those up to three
  wide and six high can lose strokes: a surface with mesh is always near.  A stricter count does not help, because a
  low rib is the same in voxels as the tip of a sharp edge, and would warn
  about pointed gears, stars and blades;
- a thin wall that turns to lace or comes out much too thin: there is mesh near
  every voxel;
- a single lost post of one to three voxels, or a field of thin posts;
- a thin plate close above a big solid, and a thin rim around one: the mesh of
  the solid counts as near;
- a single hole of one or two voxels that fills up, and at strides above 2
  single narrow slots too;
- a channel that is blocked at one end only.
"""
import os
import sys
import warnings

import numpy as np

#: Warn when the mesh holds less than this share of the filled volume ...
VOLUME_LOW = 0.5
#: ... or more than this.  Solids 8 or more samples thick measured 0.51 to 1.13
#: over all strides (one small tilted pyramid 0.45, at stride 3), and whole
#: walls and rods of 4 or more voxels 0.43 to 1.35 at the default stride.
VOLUME_HIGH = 1.5
#: Below this share the mesh is as good as gone.
VOLUME_GONE = 0.05
#: Lost voxels allowed in one block of 8 x 8 x 8 cells, in cells of stride^3
#: voxels.  At the default stride whole lattices measured up to 6.3 (where a
#: wall is cut to a feather edge) and sharp edges of 15 degrees up to 6.7.
#: Sharper edges, and spikes where such an edge is cut off at a slant, can pass
#: the limit.  A lost wall one voxel thick has 12 to 32, a lost post of 2 x 2
#: voxels 8.
LOST_CELLS_IN_BLOCK = 7.0

#: Share of the solid that only_largest_component may leave out in silence.
LEFT_OUT = 0.03


def lost_allowed(stride):
    """Lost voxels in one block that do not count as a missing wall.

    At stride 1 a cell is one voxel, and an edge loses more cells (10), a wall
    64 of them; so the limit is doubled there.
    """
    return LOST_CELLS_IN_BLOCK * stride**2 * max(stride, 2)


def sealed_allowed(stride):
    """Volume of sealed channels, in cells, that goes without a warning.

    Where solids only touch, the smoothing leaves bubbles of up to 0.5 cells
    altogether; the smallest channel that was really closed measured 1.08.  At
    stride 1 a cell is one voxel, and the last voxel of the gap beside a line
    where two cylinders touch comes out as bubbles of up to 15 voxels; a hole
    of two voxels across measures 60 on a length of 48.
    """
    return 1.0 if stride > 1 else 32.0


class ThinWallWarning(UserWarning):
    """The mesh misses part of the solid, most likely its thin walls."""


class ClosedGapWarning(UserWarning):
    """The mesh closes gaps of the solid: slots, holes or channels."""


def mesh_volume(verts, faces):
    """Volume enclosed by a triangle mesh."""
    if len(faces) == 0:
        return 0.0
    v = np.asarray(verts, dtype=np.float64)
    v = v - v.mean(axis=0)
    a, b, c = (v[np.asarray(faces)[:, i]] for i in range(3))
    return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0)


def _far_from(samples, V, stride, beyond):
    """The voxels of V with no such sample in their cell or in one next to it.

    Returns how many there are, how many in the fullest block, and that block.
    `beyond`: whether the samples past the border are of this kind.
    """
    # reach[p] = such a sample in padded p .. p + 3, on all three axes
    reach = np.pad(samples, (0, 3), constant_values=beyond)
    for axis in range(3):
        r = np.moveaxis(reach, axis, 0)
        r[:-3] = r[:-3] | r[1:-2] | r[2:-1] | r[3:]
    near = np.ix_(*(np.arange(n) // stride for n in V.shape))
    far = V & ~reach[near]
    block = far
    for axis, n in enumerate(V.shape):
        block = np.add.reduceat(
            block, np.arange(0, n, 8 * stride), axis=axis, dtype=np.int64)
    # Fullest block, the first one in z, y, x order as in the kernels
    at = np.unravel_index(np.argmax(block.T), block.T.shape)[::-1]
    return (int(np.count_nonzero(far)), int(block[at]),
            tuple(int(i) for i in at))


def field_stats(V, field, stride, isovalue=0.0):
    """Count filled, lost and closed voxels from a whole sampled field.

    NumPy counterpart of the count inside the fused kernels.  `field` holds
    every stride-th voxel, with or without a border of one empty sample.
    """
    field = np.asarray(field)
    if field.shape == tuple(-(-n // stride) for n in V.shape):
        field = np.pad(field, 1, constant_values=-128)
    inside = field > isovalue
    lost, lost_most, lost_at = _far_from(inside, V, stride, False)
    closed, closed_most, closed_at = _far_from(~inside, ~V, stride, True)
    return {'filled_voxels': int(np.count_nonzero(V)),
            'lost_voxels': lost, 'lost_in_block': lost_most, 'block': lost_at,
            'closed_voxels': closed, 'closed_in_block': closed_most,
            'closed_block': closed_at,
            **sealed_stats(*_hollows(V, field, stride, isovalue), V.shape,
                           stride, lambda points: _empty_regions(V, points))}


def _hollows(V, field, stride, isovalue):
    """The hollows of a padded field, in the form sealed_stats() takes.

    The mesh joins solid corners across a diagonal and so parts the empty
    ones: samples hang together by their 6 direct neighbours.
    """
    from scipy.ndimage import label
    # Slice by slice, like the kernels: the numbers come in the same order
    region = label((field <= isovalue).transpose(2, 0, 1))[0]
    region[region == region[0, 0, 0]] = 0
    volume = _hollow_volumes(field, region.transpose(1, 2, 0), isovalue)
    empty = np.pad(~V[::stride, ::stride, ::stride], 1).transpose(2, 0, 1)
    k, i, j = np.nonzero(region)
    keep = empty[k, i, j]
    of = region[k, i, j]
    # Stretches along j, cut to their first and last empty voxel
    new = np.ones(len(k), dtype=bool)
    new[1:] = (k[1:] != k[:-1]) | (i[1:] != i[:-1]) | (j[1:] != j[:-1] + 1)
    stretch = np.cumsum(new)[keep]
    k, i, j, of = k[keep], i[keep], j[keep], of[keep]
    first = np.flatnonzero(np.diff(stretch, prepend=0))
    last = np.append(first[1:], len(k))[:len(first)] - 1
    known, number = np.unique(of[first], return_inverse=True)
    rows = np.stack([i[first], j[first], j[last], k[first], number], axis=1)
    return rows, volume[known]


def _hollow_volumes(field, region, isovalue):
    """Volume in cells that the mesh leaves free in each closed region."""
    from voxelcad._kernels._mc_tables_lewiner import fast_tiling
    volume = np.zeros(int(region.max()) + 1)
    corners = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
                        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])
    ends = np.array([(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7),
                     (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)])
    near = region > 0
    for axis in range(3):
        n = np.moveaxis(near, axis, 0)
        n[:-1] = n[:-1] | n[1:]
    cells = np.argwhere(near)
    if len(cells) == 0:
        return volume
    at = tuple((cells[:, None] + corners).transpose(2, 0, 1))
    value, of = field[at].astype(np.float64) - isovalue, region[at]
    kind = ((value > 0) << np.arange(8)).sum(axis=1)
    for m in range(1, fast_tiling.shape[1], 3):
        c = np.flatnonzero(fast_tiling[kind, 0] > m)
        if len(c) == 0:
            break
        edge = fast_tiling[kind[c], m:m + 3].astype(int)
        a, b = ends[edge, 0], ends[edge, 1]
        va, vb = value[c[:, None], a], value[c[:, None], b]
        p = cells[c, None] + corners[a] + (va / (va - vb))[..., None] * (
            corners[b] - corners[a])
        outer = np.where(va[:, 2] > 0, b[:, 2], a[:, 2])
        np.add.at(volume, of[c, outer], np.einsum(
            'ij,ij->i', p[:, 0], np.cross(p[:, 1], p[:, 2])) / 6.0)
    return volume


def _empty_regions(V, points):
    """Region of empty voxels at each point: 0 = open to the outside.

    NumPy counterpart of connected_labels(..., empty=True) in the kernels.
    """
    from scipy.ndimage import label
    region = label(np.pad(~V, 1, constant_values=True), np.ones((3, 3, 3)))[0]
    found = region[tuple(np.asarray(points).T + 1)]
    return np.where(found == 0, -1, np.where(found == region[0, 0, 0],
                                             0, found))


def sealed_stats(rows, volume, shape, stride, regions):
    """Which hollows of a mesh are open to the outside in the voxels.

    A cavity made on purpose is closed in both.  Voxels count as connected by
    a corner too: a channel of narrow necks is a chain of closed cells
    otherwise.

    Args:
        rows: int (n, 5), stretches of samples in hollows: i, first j, last j
            and k in the padded field, and the number of the hollow. The first
            and the last sample are at empty voxels.
        volume: of each hollow, in cells of the sampling grid.
        shape, stride: of the voxels, and of the sampling.
        regions: function that takes voxel indices (n, 3) and tells the region
            of empty voxels there, 0 for the outside.

    Returns:
        dict: 'sealed_hollows', how many; 'sealed_cells', their volume in
            cells; 'sealed_at', a voxel in the largest. All zero when the
            sealed ones together are within sealed_allowed().
    """
    found = {'sealed_hollows': 0, 'sealed_cells': 0.0, 'sealed_at': (0, 0, 0)}
    if volume.sum() <= sealed_allowed(stride):
        return found
    ends = (np.concatenate([rows[:, [0, 1, 3]], rows[:, [0, 2, 3]]]).astype(
        np.int64) - 1) * stride
    is_open = (np.asarray(regions(ends)) == 0).reshape(2, -1).any(axis=0)
    sealed = np.unique(rows[is_open, 4])
    if len(sealed) == 0:
        return found
    if volume[sealed].sum() <= sealed_allowed(stride):
        return found
    largest = sealed[np.argmax(np.round(volume[sealed], 6))]
    inside = np.flatnonzero(is_open & (rows[:, 4] == largest))
    return {'sealed_hollows': len(sealed),
            'sealed_cells': float(volume[sealed].sum()),
            'sealed_at': tuple(
                int(i) for i in ends[inside[len(inside) // 2]])}


def _caller_stacklevel():
    """stacklevel that names the first frame outside this package."""
    here = os.path.dirname(os.path.abspath(__file__)) + os.sep
    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and os.path.abspath(
            frame.f_code.co_filename).startswith(here):
        frame, level = frame.f_back, level + 1
    return level


def _place(grid, block, stride):
    """Middle of a block of 8^3 cells in the part's coordinates, as text."""
    first = [i * 8 * stride for i in block]
    return _position(grid, [(a + min(a + 8 * stride, int(n))) / 2.0
                            for a, n in zip(first, grid.res_vector)])


def _position(grid, voxels):
    """A place, in voxels from the corner of the grid, in the part's
    coordinates, as text.

    Written to the decimal place of the voxel size, however far the part is
    from the origin.
    """
    words = []
    for lim, d, middle in zip((grid.xlim, grid.ylim, grid.zlim),
                              grid.voxel_size_vector, voxels):
        decimals = max(0, int(np.ceil(-np.log10(float(d)))))
        # + 0.0 turns -0.0 into 0.0
        at = round(float(lim[0]) + middle * float(d), decimals) + 0.0
        words.append(f"{at:.{decimals}f}")
    return f"({', '.join(words)})"


def voxel_size_text(voxel_size, parts=1):
    """The voxel size, or a fraction of it, as one would pass it."""
    size = [f"{float(v) / parts:.3g}" for v in voxel_size]
    return size[0] if len(set(size)) == 1 else f"({', '.join(size)})"


def _quarter(voxel_size):
    """The voxel size to advise where mc_stride=1 is not enough.

    Walls and rods from half a voxel up come out with it at mc_stride=1; half
    the size is enough for walls, but not for rods.
    """
    return voxel_size_text(voxel_size, 4)


def _wall_needed(stride, filter_first):
    """How many voxels a wall takes at this sampling, in words."""
    if filter_first:
        return (f"a wall needs about {stride + 1} voxels, and a round rod "
                f"{2 * stride}, to come out whole")
    return f"a wall needs about {2 * stride} voxels to come out whole"


def warn_if_lost(stats, grid, stride, filter_first=False):
    """Emit a ThinWallWarning if the mesh misses part of the solid."""
    filled, lost = stats['filled_voxels'], stats['lost_voxels']
    if filled == 0:
        return
    voxel = grid.voxel_size_vector.astype('float64')
    solid = filled * float(np.prod(voxel))
    ratio = stats['volume'] / solid
    numbers = (f"the mesh encloses {stats['volume']:.4g} cubic units, the "
               f"filled voxels {solid:.4g} ({100 * ratio:.3g}%)")
    if stats['volume'] <= 0.0:
        what = (f"The mesh is empty: all {filled} filled voxels "
                f"({solid:.4g} cubic units) are lost")
    elif ratio < VOLUME_GONE:
        what = f"There is almost nothing left of this part: {numbers}"
    elif ratio < VOLUME_LOW:
        what = f"The mesh holds less than half of this part: {numbers}"
    elif stats['lost_in_block'] > lost_allowed(stride):
        what = (f"Part of the solid is missing from the mesh: {lost} of "
                f"{filled} filled voxels have no mesh near them, most of all "
                f"around {_place(grid, stats['block'], stride)}")
    elif ratio > VOLUME_HIGH:
        what = f"Walls come out thicker than drawn: {numbers}"
    else:
        return

    if stride > 1:
        advice = (f"The mesh samples every {stride} voxels (mc_stride="
                  f"{stride}), and {_wall_needed(stride, filter_first)}. "
                  f"Use mc_stride=1.")
    else:
        advice = (f"A wall needs about 2 voxels to come out whole. For walls "
                  f"as thin as one voxel, keep mc_stride=1 and use voxel_size="
                  f"{_quarter(grid.voxel_size)} (64 times as many voxels, so "
                  f"64 times the memory).")
    warnings.warn(f"{what}. {advice}", ThinWallWarning,
                  stacklevel=_caller_stacklevel())


def warn_if_closed(stats, grid, stride, filter_first=False):
    """Emit a ClosedGapWarning if the mesh fills or seals gaps of the solid."""
    voxel = float(np.prod(grid.voxel_size_vector.astype('float64')))
    what = []
    if stats['sealed_hollows']:
        n = stats['sealed_hollows']
        volume = stats['sealed_cells'] * voxel * stride**3
        at = _position(grid, [i + 0.5 for i in stats['sealed_at']])
        what.append(
            f"Channels of this part are sealed in the mesh: {n} hollow"
            f"{'s' * (n > 1)} ({volume:.4g} cubic units) with no way out, "
            f"where the voxels are open to the outside, the largest around "
            f"{at}.")
    if stats['closed_in_block'] > lost_allowed(stride):
        n = stats['closed_voxels']
        what.append(
            f"Gaps of this part are filled up in the mesh: {n} empty voxels "
            f"({n * voxel:.4g} cubic units) have only solid near them, most "
            f"of all around {_place(grid, stats['closed_block'], stride)}.")
    if not what:
        return
    if stride > 1:
        needs = f"a gap needs about {2 * stride + 1} voxels"
        if filter_first:
            needs = (f"a slot needs about {stride + 1} voxels, and a round "
                     f"hole {2 * stride},")
        what.append(f"The mesh samples every {stride} voxels (mc_stride="
                    f"{stride}), and {needs} to stay open. Use mc_stride=1.")
        if not filter_first:
            what.append(f"The default, without method='cdt' and "
                        f"filter_first=False, is enough, and makes a smaller "
                        f"file, for slots of {stride + 1} voxels or more and "
                        f"round holes of {2 * stride} or more.")
    else:
        what.append(f"A slot needs about 2 voxels to stay open, a round hole "
                    f"3. For narrower ones, keep mc_stride=1 and use voxel_size="
                    f"{_quarter(grid.voxel_size)} (64 times as many voxels, "
                    f"so 64 times the memory).")
    warnings.warn(" ".join(what), ClosedGapWarning,
                  stacklevel=_caller_stacklevel())


def left_out_stats(before, kept, packed, shape, grid, stride):
    """What picking the largest piece left out of one connected body.

    Bodies that are separate in the voxels too are not counted: to leave those
    out is what only_largest_component is for.

    Args:
        before, kept: PyVista meshes, `kept` made of whole pieces of `before`.
        packed, shape, grid, stride: the voxels, and the sampling.

    Returns:
        dict: 'left_out' pieces, their 'left_out_volume', and 'left_out_at',
            the middle of the largest, in voxels from the corner of the grid.
    """
    found = {'left_out': 0, 'left_out_volume': 0.0, 'left_out_at': (0, 0, 0)}
    if kept.n_cells == before.n_cells or kept.n_cells == 0:
        return found
    piece = np.asarray(before.connectivity().cell_data['RegionId'])
    faces = before.faces.reshape(-1, 4)[:, 1:]
    voxel = grid.voxel_size_vector.astype('float64')
    origin = [grid.xlim[0], grid.ylim[0], grid.zlim[0]]
    # In voxels from the corner of the grid
    corner = ((np.asarray(before.points, dtype=np.float64) - origin)
              / voxel)[faces]
    middle = corner.mean(axis=1)
    cross = np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
    order = np.argsort(piece, kind='stable')
    count = np.bincount(piece)
    first = np.cumsum(count) - count
    volume = np.bincount(piece, np.einsum(
        'ij,ij->i', corner[:, 0] - middle[0],
        np.cross(corner[:, 1] - middle[0], corner[:, 2] - middle[0])) / 6.0)
    # A piece is kept if a corner of it is
    row = np.dtype((np.void, 12))
    was_kept = np.isin(
        np.ascontiguousarray(before.points[faces[order[first], 0]],
                             dtype=np.float32).view(row).ravel(),
        np.ascontiguousarray(kept.points, dtype=np.float32).view(row).ravel())
    # Cavities count as nothing: they are pieces with a negative volume
    solid = volume > 0
    if volume[solid & ~was_kept].sum() <= LEFT_OUT * volume[solid].sum():
        return found
    # Look for the voxels of a piece just inside some 200 of its triangles
    nth = np.arange(len(piece)) - np.repeat(first, count)
    some = order[nth % np.repeat(-(-count // 200), count) == 0]
    inward = -cross[some] / np.maximum(
        np.linalg.norm(cross[some], axis=1), 1e-30)[:, None]
    points = np.concatenate([middle[some] + depth * stride * inward
                             for depth in (0.0, 0.5, 1.0)])
    points = np.clip(np.floor(points).astype(np.int64), 0,
                     np.array(shape, dtype=np.int64) - 1)
    body = _filled_bodies(packed, shape, points)
    owner = np.tile(piece[some], 3)
    pairs, votes = np.unique(np.stack([owner, body], 1)[body > 0], axis=0,
                             return_counts=True)
    body_of = np.zeros(len(count), dtype=np.int64)
    for i in np.argsort(votes, kind='stable'):      # the most votes last
        body_of[pairs[i, 0]] = pairs[i, 1]
    lost = solid & ~was_kept & (body_of > 0) & np.isin(
        body_of, body_of[was_kept])
    if lost.any():
        largest = np.argmax(np.where(lost, volume, 0.0))
        found = {'left_out': int(lost.sum()),
                 'left_out_volume': float(volume[lost].sum() * voxel.prod()),
                 'left_out_at': tuple(
                     float(x) for x in middle[piece == largest].mean(axis=0))}
    return found


def _filled_bodies(packed, shape, points):
    """Connected body of filled voxels at each point, 0 or less for none."""
    from voxelcad._kernels import connected_labels
    if connected_labels is not None:
        return connected_labels(packed, *shape, points)
    from scipy.ndimage import label
    V = np.unpackbits(packed)[:int(np.prod(shape))].reshape(
        shape, order='F')
    return label(V, np.ones((3, 3, 3)))[0][tuple(points.T)]


def warn_if_left_out(stats, grid, stride, filter_first=False):
    """Emit a ThinWallWarning if the largest piece is only part of a body."""
    volume = stats.get('left_out_volume', 0.0)
    solid = stats['filled_voxels'] * float(
        np.prod(grid.voxel_size_vector.astype('float64')))
    if volume <= LEFT_OUT * solid:
        return
    n = stats['left_out']
    if stride > 1:
        advice = (f"The mesh samples every {stride} voxels (mc_stride="
                  f"{stride}), and {_wall_needed(stride, filter_first)}. "
                  f"Use mc_stride=1.")
    else:
        advice = (f"A wall needs about 2 voxels to come out whole. Keep "
                  f"mc_stride=1 and use voxel_size="
                  f"{_quarter(grid.voxel_size)} (64 times as many voxels, so "
                  f"64 times the memory).")
    warnings.warn(
        f"only_largest_component=True left out {100 * volume / solid:.3g}% of "
        f"this part: {n} piece{'s' * (n > 1)} ({volume:.4g} cubic units), the "
        f"largest around {_position(grid, stats['left_out_at'])}. In the "
        f"voxels they are connected to the piece that was kept, but the mesh "
        f"lost the thin wall between. {advice} To keep all pieces, use "
        f"only_largest_component=False.",
        ThinWallWarning, stacklevel=_caller_stacklevel())


def check_mesh(stats, grid, stride, filter_first=False):
    """Warn about everything that the mesh lost or closed."""
    warn_if_lost(stats, grid, stride, filter_first)
    warn_if_closed(stats, grid, stride, filter_first)
    warn_if_left_out(stats, grid, stride, filter_first)
