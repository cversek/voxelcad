"""Can this part be made?  Wall thickness, thin walls, casting, pore sizes.

What is measured
----------------
The *local thickness* at a voxel is the diameter of the largest ball that lies
inside the solid and contains the voxel.  It is not the distance to the
surface: that is small at the skin of any wall, however thick the wall is.

The ball of diameter d is a set of voxels: those whose centres lie within d/2
of the ball's centre.  Along each axis the centre is on a voxel or halfway
between two, and the ball is at least d wide, counted in whole voxels.  So

- a wall n voxels thick along an axis measures exactly n voxels, odd or even;
- thicknesses are whole numbers of voxels.  Oblique walls are right to about
  one voxel, small round parts can read 1.6 voxels low (tested, not proved);
- a sharp edge is thin.  No ball reaches into the corner of a cube, so a few
  voxels there measure less than the cube.

Removing thin walls keeps the voxels with a local thickness of `min_wall` or
more.  That is a union of morphological openings, one for each ball at least
that big, and hence itself an opening: a second pass changes nothing.

Everything outside the grid is empty.  A solid that touches the border has a
surface there, as it has in the exported mesh.  Where the part goes on beyond
the grid, pad it first: np.pad(V, n, mode='edge').

This is about walls the *process* cannot make.  Walls lost by the *mesh*,
because it samples too few voxels, are what voxelcad.ThinWallWarning is about.
"""
import itertools
import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

#: Sizes closer than this, relatively, are the same size.  Grids hold their
#: voxel size as float32, which is good to 6e-8.
SAME_SIZE = 1e-6
#: Voxels handled at once in a sweep: a block has to fit the processor's cache.
BLOCK = 1 << 17
#: Largest ball, in half voxels, of the first round of plaster_flow_check().
FIRST_REACH = 16


# --- input ------------------------------------------------------------------

def _is_model(voxels):
    return hasattr(voxels, 'render_volume')


def _load(voxels, voxel_size, name="voxels"):
    """Return (3D boolean array, voxel size of each axis)."""
    if _is_model(voxels):
        voxels.render_volume()
        V = voxels._unpack_volume()
        own = np.asarray(voxels.grid.voxel_size_vector, dtype=np.float64)
        if voxel_size is None:
            return V, own
        h = _voxel_size(voxel_size)
        if not np.allclose(h, own, rtol=1e-5, atol=0):
            raise ValueError(
                f"voxel_size={voxel_size} is not the voxel size of {name}, "
                f"{own.tolist()}. Leave it None to use the model's own.")
        return V, own
    V = np.asarray(voxels)
    if V.ndim != 3:
        raise ValueError(f"{name} must be a 3D boolean array or a VoxelModel, "
                         f"got an array of shape {V.shape}")
    if voxel_size is None:
        raise ValueError("voxel_size is needed with an array")
    return V.astype(bool, copy=False), _voxel_size(voxel_size)


def _voxel_size(voxel_size):
    h = np.asarray(voxel_size, dtype=np.float64)
    if h.shape not in ((), (1,), (3,)) or not (
            np.all(np.isfinite(h)) and np.all(h > 0)):
        raise ValueError(f"voxel_size must be a positive number or three of "
                         f"them, got {voxel_size!r}")
    return h * np.ones(3)


def _length(value, name):
    value = float(value)
    if not value > 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _metric(distance):
    if distance not in ("euclidean", "chessboard"):
        raise ValueError(f"distance must be 'euclidean' or 'chessboard', "
                         f"got {distance!r}")
    return distance == "chessboard"


def _label():
    """scipy's component labelling; scipy is an optional dependency."""
    try:
        from scipy.ndimage import label
    except ImportError as e:
        raise ImportError(
            "This check looks for connected regions and needs scipy. "
            "Install it: pip install scipy") from e
    return label


def _bounding_box(V):
    """Slices of the smallest box around the True voxels, or None."""
    box = []
    for axis in range(3):
        others = tuple(i for i in range(3) if i != axis)
        at = np.flatnonzero(V.any(axis=others))
        if len(at) == 0:
            return None
        box.append(slice(int(at[0]), int(at[-1]) + 1))
    return tuple(box)


# --- balls ------------------------------------------------------------------
#
# Lengths are counted in half voxels, because a ball centre can lie halfway
# between two voxels.  Squared lengths are integers, k_x^2 a_x + k_y^2 a_y +
# k_z^2 a_z, so that "inside the ball" never depends on rounding.  Without that
# a second opening could remove a voxel that the first one kept.

def _weights(h):
    """The integers a_x, a_y, a_z above, and the dtype that holds the sums."""
    parts = [Fraction(float(v / h.max())).limit_denominator(100) for v in h]
    if all(abs(float(p) * h.max() / v - 1) <= SAME_SIZE
           for p, v in zip(parts, h)):
        # Simple ratios, such as 1 : 1 : 2, are exact
        n = math.lcm(*(p.denominator for p in parts))
        a = tuple(int(p * n)**2 for p in parts)
        return a, np.int32 if max(a) <= 100 else np.int64
    return tuple(max(1, int(round(w)))
                 for w in (h / h.max())**2 * 2.0**30), np.int64


def _count(diameter, h):
    """Voxels needed along each axis to make up a diameter."""
    return [max(1, int(np.ceil(diameter / float(v) * (1 - SAME_SIZE))))
            for v in h]


def _sizes(h, a, counts):
    """Diameters to look at, up to counts voxels wide, with their squares.

    These are the thicknesses a wall can have: whole numbers of voxels along
    x, y or z.
    """
    sizes = []
    for diameter, square in sorted((n * float(h[i]), n * n * a[i])
                                   for i in range(3)
                                   for n in range(1, counts[i] + 1)):
        if sizes and diameter <= sizes[-1][0] * (1 + SAME_SIZE):
            continue
        if all(n <= m for n, m in zip(_count(diameter, h), counts)):
            sizes.append((diameter, square))
    return sizes


def _first_at_least(sizes, size):
    """Index of the smallest diameter that is `size` or more, or len(sizes)."""
    return next((i for i, (diameter, _) in enumerate(sizes)
                 if diameter >= size * (1 - SAME_SIZE)), len(sizes))


def _ball(size, half, h, a):
    """(width in voxels, squared radius) of a ball.

    half says for each axis whether the centre is halfway between two voxels.
    """
    diameter, square = size
    # As many voxels as make up the diameter, and odd or even as the centre
    # asks for
    width = [n + ((n % 2 == 0) != even)
             for n, even in zip(_count(diameter, h), half)]
    offset = [w if even else 0 for w, even in zip(a, half)]
    # Half the diameter, or more where the ball would otherwise be less than
    # `width` voxels wide along an axis.  This keeps a ball out of a wall that
    # is thinner than its diameter.
    radius2 = max([square] + [(n - 1)**2 * w + sum(offset) - offset[i]
                              for i, (n, w) in enumerate(zip(width, a))])
    return width, radius2


# --- distance transforms ----------------------------------------------------

def _sweep(f, axis, a, shift, edge):
    """Replace f by the lowest f(j) + a (distance to j)^2 along an axis.

    The parabola is built up from steps to the next neighbour that cost more
    and more, 1 + 3 + 5 + ... = k^2, so the work follows the size of the
    balls and not of the grid.

    That is what happens without the compiled kernel, which gets the same
    numbers in a time that does not depend on the size of the balls.

    shift  0: results at the same places as f;
           1: results half a voxel further, -1: half a voxel back.
    edge   value of f outside the grid.
    """
    from voxelcad import _kernels
    if _kernels.lowest_along_axis is not None and f.size:
        _kernels.lowest_along_axis(f, axis, a, shift, edge)
        return
    g = np.moveaxis(f, axis, 0)
    n, across, rest = g.shape
    step = max(1, BLOCK // max(1, n * rest))
    for start in range(0, across, step):
        part = g[:, start:start + step]
        if shift <= 0 and not part.any():
            continue        # nothing here, and nothing to add
        b = np.full((n + 2,) + part.shape[1:], edge, dtype=f.dtype)
        b[1:-1] = part
        if shift:
            first, second = (b[1:-1], b[2:]) if shift > 0 else (b[:-2], b[1:-1])
            b[1:-1] = np.minimum(first, second) + a
            b[0] = b[-1] = edge + a
        inner = b[1:-1]
        for k in range(1, n + 2):
            cost = 8 * k * a if shift else 4 * (2 * k - 1) * a
            if cost >= int(inner.max()) - int(b.min()):
                break
            near = np.minimum(b[:-2], b[2:])
            near += cost
            np.minimum(inner, near, out=inner)
        part[...] = inner


def _rooms(region, a, dtype, limit, open_outside=False):
    """Yield (half, room) for each of the eight kinds of ball centre.

    room is the squared distance from each centre to the nearest voxel that is
    not in region.  That voxel lies just outside the largest ball around the
    centre.  Distances end at `limit`.  With open_outside the outside of the
    grid is no obstacle.  half counts up with x fastest, as _covered() needs.
    """
    def go(f, axis, edge, half):
        if axis < 0:
            np.minimum(f, dtype(limit), out=f)
            # Half the memory and twice the speed later on
            yield half, (f.astype(np.int16) if f.max() <= 30000 else f)
            return
        for even in (False, True):
            g = f if even else f.copy()
            _sweep(g, axis, a[axis], int(even), edge)
            yield from go(g, axis - 1, edge + (a[axis] if even else 0),
                          (even,) + half)

    yield from go(np.where(region, dtype(limit), dtype(0)), 2,
                  limit if open_outside else 0, ())


def _covered(balls, a):
    """Voxels inside any of the given balls, or None if there are no balls.

    balls: for each kind of centre, in the order of _rooms(), (half, f) where f
    is minus the squared radius of the ball at each centre and 0 where there is
    none, or None if there are none at all.  Changes f.  A voxel is inside if
    it is closer than the radius.
    """
    # After the sweep along an axis the results lie on voxels, whatever `half`
    # was, so two kinds of centre merge into one: 8 sweeps, then 4, then 2.
    waiting = [None] * 3
    for half, f in balls:
        for axis in range(3):
            if f is not None:
                _sweep(f, axis, a[axis], -int(half[axis]), 0)
                if waiting[axis] is not None:
                    np.minimum(f, waiting[axis], out=f)
            else:
                f = waiting[axis]
            waiting[axis] = None if half[axis] else f
            if not half[axis]:
                break
    return None if f is None else f < 0


def _largest(room, centres):
    """For _covered(): the largest ball around each of these centres.

    Also when only a smaller one was asked for, because a smaller ball reaches
    all of it by moving about inside.
    """
    if not centres.any():
        return None
    return np.where(centres, -room, room.dtype.type(0))


def _limit(shape, a):
    """More than any squared distance to the outside of a grid."""
    return min((n + 1)**2 * w for n, w in zip(shape, a)) + sum(a)


# --- boxes, the balls of the chessboard distance ----------------------------

def _box_starts(V, width):
    """Lowest corners of all boxes of width voxels that lie inside V."""
    r = V.copy()
    for axis, n in enumerate(width):
        m = np.moveaxis(r, axis, 0)
        done = 1
        while done < n:
            s = min(done, n - done)
            m[:-s] &= m[s:]
            m[-s:] = False
            done += s
    return r


def _box_centres(V, width):
    """Centres of these boxes, placed as the centres of the balls are."""
    starts = _box_starts(V, width)
    lead = [(n - 1) // 2 for n in width]
    centres = np.zeros_like(V)
    centres[tuple(slice(k, None) for k in lead)] = starts[
        tuple(slice(0, n - k) for n, k in zip(V.shape, lead))]
    return centres


def _fill_boxes(starts, width):
    """Voxels in the boxes with these lowest corners.  Changes starts."""
    for axis, n in enumerate(width):
        m = np.moveaxis(starts, axis, 0)
        n = min(n, len(m))
        done = 1
        while done < n:
            s = min(done, n - done)
            m[s:] |= m[:-s]
            done += s
    return starts


def _near(V, far):
    """Voxels with a voxel of V up to `far` + 1 away along each axis."""
    up = _fill_boxes(V.copy(), [n + 2 for n in far])
    turned = up[::-1, ::-1, ::-1]
    _fill_boxes(turned, [n + 2 for n in far])
    return up


def _open_box(V, width):
    if any(n > m for n, m in zip(width, V.shape)):
        return np.zeros_like(V)
    return _fill_boxes(_box_starts(V, width), width)


# --- wall thickness ---------------------------------------------------------

def _local_thickness(V, h, chessboard=False, top=None):
    out = np.zeros(V.shape, dtype=np.float32)
    box = _bounding_box(V)
    if box is None:
        return out
    V, T = V[box], out[box]
    a, dtype = _weights(h)
    sizes = _sizes(h, a, V.shape)
    if top is not None:
        sizes = sizes[:_first_at_least(sizes, top) + 1]
    rooms = list(_rooms(V, a, dtype, _limit(V.shape, a)))
    most = max(int(room.max()) for _, room in rooms)
    todo = V.copy()
    last = {half: most for half, _ in rooms}

    def balls(size, box, near):
        for half, room in rooms:
            width, radius2 = _ball(size, half, h, a)
            before, last[half] = last[half], radius2
            r = room[box]
            centres = near & (r > radius2)
            if chessboard:
                # The smallest box that holds the diameter; at the other
                # centres it would have to be a voxel wider
                if width != _count(size[0], h):
                    yield half, None
                    continue
                centres &= _box_centres(V, width)[box]
                # No more than this ball, which lies inside the box
                r = np.full_like(r, radius2 + 1)
            else:
                # The balls of the other centres have been drawn already
                centres &= r <= before
            yield half, _largest(r, centres)

    # From the largest ball down; each voxel gets the first that covers it
    for size in reversed(sizes):
        if size[1] >= most:
            continue
        # Only balls near a voxel without a size matter.  A ball ends where
        # that of the last size began, at `far` voxels or before.
        far = [int((max(last.values()) / w)**0.5) // 2 + 2 for w in a]
        box = _bounding_box(todo)
        if box is None:
            break
        box = tuple(slice(max(0, s.start - n), s.stop + n)
                    for s, n in zip(box, far))
        inside = _covered(balls(size, box, _near(todo[box], far)), a)
        if inside is not None:
            inside &= todo[box]
            T[box][inside] = size[0]
            todo[box] &= ~inside
    return out


def measure_wall_thickness(voxels, voxel_size=None, distance="euclidean",
                           max_thickness=None):
    """Local thickness of the solid at every voxel.

    The diameter of the largest ball that lies inside the solid and contains
    the voxel, in whole voxels; see the top of this module.

    Args:
        voxels: 3D boolean array, True where solid, or a VoxelModel.
        voxel_size: Edge length of a voxel, or three of them. None takes the
            size from the model.
        distance: "euclidean" is exact. "chessboard" is stricter: the box
            around the ball, along the axes, has to lie inside the solid too.
            It never says more than "euclidean", and much less on oblique
            walls and at edges.
        max_thickness: Stop here: every wall at least this thick gets the
            first size that is. Much faster for bulky parts when the question
            is only whether something is thinner.

    Returns:
        float32 array of the shape of the voxels, in the unit of voxel_size, 0
        in the void. Compare it with a Python float (`t < 0.6`).
    """
    chessboard = _metric(distance)
    if max_thickness is not None:
        max_thickness = _length(max_thickness, "max_thickness")
    V, h = _load(voxels, voxel_size)
    return _local_thickness(V, h, chessboard, max_thickness)


def _open(V, h, min_wall, chessboard):
    out = np.zeros_like(V)
    box = _bounding_box(V)
    if box is None:
        return out
    V = V[box]
    if chessboard:
        out[box] = _open_box(V, _count(min_wall, h))
        return out
    a, dtype = _weights(h)
    sizes = _sizes(h, a, V.shape)
    i = _first_at_least(sizes, min_wall)
    if i == len(sizes):
        return out

    def balls():
        for half, room in _rooms(V, a, dtype, _limit(V.shape, a)):
            yield half, _largest(room, room > _ball(sizes[i], half, h, a)[1])

    kept = _covered(balls(), a)
    if kept is not None:
        out[box] = kept
    return out


def _largest_component(V, label):
    """Share of the solid in its largest piece; pieces touch face to face."""
    box = _bounding_box(V)
    if box is None:
        return 0.0
    labels, n = label(V[box])
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    return float(sizes.max() / sizes.sum())


def open_thin_walls(voxels, voxel_size, min_wall, distance="euclidean"):
    """Remove everything thinner than min_wall.

    Keeps exactly the voxels with measure_wall_thickness() >= min_wall: walls
    of min_wall stay, walls one voxel thinner go. Material is never added. A
    min_wall that is not a whole number of voxels counts as the next larger
    one. Sharp edges lose a little too, being thin; see the top of this module.

    With distance="chessboard" the balls are boxes along the axes. Edges
    parallel to an axis then stay sharp, but oblique walls that are thick
    enough are removed as well.

    Args:
        voxels: 3D boolean array, True where solid, or a VoxelModel.
        voxel_size: Edge length of a voxel, or three of them; None takes the
            size from the model.
        min_wall: Thinnest wall that can be made, in the same unit.
        distance: "euclidean" or "chessboard".

    Returns:
        (opened, stats): a boolean array of the same shape, and a dict of
        fractions between 0 and 1:

        sub_spec_before, sub_spec_after: solid below min_wall, of the input
            and, measured again, of the result
        retained_fraction: solid that is left
        largest_component_before, largest_component_fraction: the largest
            connected piece as a share of the solid, of the input and of the
            result. If it drops, the opening has cut the part into pieces.
    """
    chessboard = _metric(distance)
    min_wall = _length(min_wall, "min_wall")
    label = _label()
    V, h = _load(voxels, voxel_size)
    opened = _open(V, h, min_wall, chessboard)
    again = _open(opened, h, min_wall, chessboard)
    n, n_opened, n_again = (int(np.count_nonzero(x))
                            for x in (V, opened, again))
    stats = {
        'sub_spec_before': 1.0 - n_opened / n if n else 0.0,
        'sub_spec_after': 1.0 - n_again / n_opened if n_opened else 0.0,
        'retained_fraction': n_opened / n if n else 1.0,
        'largest_component_before': _largest_component(V, label),
        'largest_component_fraction': _largest_component(opened, label),
    }
    return opened, stats


# --- the void ---------------------------------------------------------------

def _load_porous(solid, envelope, voxel_size):
    """Return (solid, interior void, voxel size)."""
    S, h = _load(solid, voxel_size, "solid")
    if _is_model(solid) and _is_model(envelope):
        ours, theirs = solid.grid, envelope.grid
        for lim, other, d in zip((ours.xlim, ours.ylim, ours.zlim),
                                 (theirs.xlim, theirs.ylim, theirs.zlim), h):
            if other[0] < lim[0] - d / 2 or other[1] > lim[1] + d / 2:
                raise ValueError(
                    "The envelope is larger than the grid of the solid, so "
                    "part of the void would not be seen. Make the solid on a "
                    "grid that holds the envelope, or pass two arrays.")
        packed = envelope.render_on_grid(ours)
        E = np.unpackbits(packed)[:S.size].reshape(S.shape, order='F')
        E = E.astype(bool)
    else:
        E, _ = _load(envelope, None if _is_model(envelope) else h, "envelope")
    if E.shape != S.shape:
        raise ValueError(f"solid and envelope must have the same shape, got "
                         f"{S.shape} and {E.shape}")
    return S, E & ~S, h


def _reached(S, h, size, label):
    """Voxels that a ball of diameter `size` covers, coming from outside.

    The ball starts outside the grid, moves from voxel to voxel along the axes
    and never overlaps the solid.
    """
    if size > max(n * v for n, v in zip(S.shape, h)) * (1 + SAME_SIZE):
        return np.zeros_like(S)
    a, dtype = _weights(h)
    # Balls are looked at up to a fixed size, `reach`, the same for a whole
    # range of balls.  Then the places and the balls of a larger one are among
    # those of a smaller one, and it cannot reach a voxel that the other misses.
    reach = FIRST_REACH
    while True:
        counts = [int(np.ceil(reach * h.max() / v)) for v in h]
        sizes = [s for s in _sizes(h, a, counts) if s[1] <= reach**2 * max(a)]
        i = _first_at_least(sizes, size)
        if i < len(sizes):
            break
        reach *= 2
        smaller = sizes[-1][0]

    # Balls can be up to a voxel wider than their diameter
    most = reach + 2
    pad = [int(np.ceil(most / 2 * h.max() / v)) + 2 for v in h]
    free = ~np.pad(S, [(p, p) for p in pad])

    def balls():
        for half, room in _rooms(free, a, dtype, most**2 * max(a),
                                 open_outside=True):
            labels, _ = label(room > _ball(sizes[i], half, h, a)[1])
            # The corner of the padding is outside, with room for every ball
            outside = labels == labels[0, 0, 0]
            del labels
            yield half, _largest(room, outside)

    reached = _covered(balls(), a)[
        tuple(slice(p, p + n) for p, n in zip(pad, S.shape))]
    if reach > FIRST_REACH:
        # The same from one range to the next: what the largest ball of the
        # range before cannot reach, this one cannot either
        reached = reached & _reached(S, h, smaller, label)
    return reached


def plaster_flow_check(solid, envelope, voxel_size, plaster_dia,
                       return_map=False):
    """How much of the interior void can the casting plaster not reach?

    A ball of plaster_dia comes from outside and moves through the void. What
    it cannot cover, because it is sealed off or behind a throat that is too
    narrow, is trapped. A throat of exactly plaster_dia lets it pass, one a
    voxel narrower does not. Void that is narrower than the ball is trapped
    too, also the last bit of a sharp inner corner.

    The same question tells whether a liquid carrying particles of that size
    fills a porous part. It is about geometry only, not about fill time or
    trapped air.

    Args:
        solid: 3D boolean array, True where solid, or a VoxelModel.
        envelope: Outer shape of the part, filled: an array of the same shape
            or a VoxelModel. The interior void is what it holds besides the
            solid.
        voxel_size: Edge length of a voxel, or three of them; None takes the
            size from the model.
        plaster_dia: Diameter of the ball, in the same unit; rounded up to
            whole voxels. A ball larger than the part's longest side enters
            nowhere.
        return_map: Also return where the plaster is missing.

    Returns:
        dict with trapped_pct and accessible_pct, which add up to 100 (0 and
        100 when there is no void), and with return_map `trapped`, a boolean
        array. Low trapped_pct means castable.
    """
    plaster_dia = _length(plaster_dia, "plaster_dia")
    label = _label()
    S, void, h = _load_porous(solid, envelope, voxel_size)
    trapped = np.zeros_like(S)
    pct = 0.0
    if void.any():
        box = _bounding_box(S | void)
        trapped[box] = void[box] & ~_reached(S[box], h, plaster_dia, label)
        pct = 100.0 * np.count_nonzero(trapped) / np.count_nonzero(void)
    result = {'trapped_pct': float(pct), 'accessible_pct': 100.0 - float(pct)}
    if return_map:
        result['trapped'] = trapped
    return result


def pore_stats(solid, envelope, voxel_size=None):
    """Pore sizes of the interior void, as diameters of inscribed balls.

    The local thickness of the void inside the envelope, at each of its voxels.
    The balls stay inside the envelope, so pores cut by the outer surface
    measure less there; that and sharp corners make up much of p5. The median
    is the more reliable number.

    Args:
        solid, envelope, voxel_size: See plaster_flow_check().

    Returns:
        dict with the diameters `median` (typical channel), `p5` (5 % of the
        void is in pores this size or smaller) and `max` (largest pore); all 0
        when there is no void.
    """
    _, void, h = _load_porous(solid, envelope, voxel_size)
    sizes = np.sort(_local_thickness(void, h)[void])
    if len(sizes) == 0:
        return {'median': 0.0, 'p5': 0.0, 'max': 0.0}

    def percentile(q):
        # A size that occurs, not a mean of two
        return float(sizes[max(0, int(np.ceil(q * len(sizes))) - 1)])

    return {'median': percentile(0.5), 'p5': percentile(0.05),
            'max': float(sizes[-1])}


# --- a vendor's rules -------------------------------------------------------

#: Material thinner than a size counts as an edge while it stays this close, as
#: a share of that size, to material that is not.  A right-angled corner keeps
#: within 0.37; a wall goes on.  With half a voxel of slack for the counting,
#: wedges down to 35 degrees pass as edges.
EDGE_REACH = 0.5
#: A wire is longer than it is wide by more than this; anything else is a wall.
WIRE_SLIMNESS = 0.2


@dataclass(frozen=True)
class VendorRules:
    """What a print or cast service accepts.  Lengths in mm.

    min_wire_supported is for a wire held at two ends or more, and
    min_wire_unsupported for one that sticks out.  max_file_mb counts MB of
    1000000 bytes.  shrink_pct is for your own allowance: lint() does not
    look at it.  source says where the numbers were read, and when.
    """
    name: str
    min_wall: float
    min_wire_unsupported: float
    min_wire_supported: float
    clearance: float
    bbox_max: tuple
    max_parts: int
    max_file_mb: float
    shrink_pct: float = 0.0
    source: str = ""


#: For the natural finish.  The polished ones need walls of 0.8 mm:
#: dataclasses.replace(SHAPEWAYS_STERLING_SILVER, min_wall=0.8).
#: Two parts may share a file only if they are identical, which is not checked.
#: Their help pages say 64 MB and 1 million triangles; that many are 50 MB.
SHAPEWAYS_STERLING_SILVER = VendorRules(
    name="Shapeways, 925 sterling silver, natural finish",
    min_wall=0.6, min_wire_unsupported=1.0, min_wire_supported=0.8,
    clearance=0.3, bbox_max=(89.0, 89.0, 100.0), max_parts=2,
    max_file_mb=50.0, shrink_pct=3.0,
    source="https://www.shapeways.com/materials/silver-925, 2026-12-23")


@dataclass(frozen=True)
class Check:
    """One line of a report.  passed is None where it could not be decided."""
    rule: str
    measured: object
    limit: object
    passed: object
    found: str
    wanted: str

    def __str__(self):
        verdict = {True: "OK", False: "FAIL", None: "LOOK"}[self.passed]
        return f"{self.rule:<17}{self.found:<27}{self.wanted:<27}{verdict}"


@dataclass(frozen=True)
class Report:
    """What lint() found.  print() it, or ask for report['min wall']."""
    rules: VendorRules
    checks: tuple

    def __getitem__(self, rule):
        for check in self.checks:
            if check.rule == rule:
                return check
        raise KeyError(rule)

    @property
    def passed(self):
        """True only if every rule was checked and holds."""
        return all(check.passed is True for check in self.checks)

    def __str__(self):
        failed = [c.rule for c in self.checks if c.passed is False]
        unsure = [c.rule for c in self.checks if c.passed is None]
        result = "PASS"
        if failed:
            result = f"FAIL ({', '.join(failed)})"
        elif unsure:
            result = f"LOOK CLOSER ({', '.join(unsure)})"
        return "\n".join([self.rules.name, *map(str, self.checks),
                          f"RESULT: {result}"])


def _voxelize(mesh, h):
    """Voxels whose centres a closed mesh encloses, with an empty border."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkImagingStencil import (vtkImageStencilToImage,
                                              vtkPolyDataToImageStencil)
    low, high = np.reshape(mesh.bounds, (3, 2)).T
    # Lengths in a part are often whole numbers of voxels.  A quarter of a
    # voxel in, no centre then lies on a surface, where it could go either way.
    origin = low - 0.75 * h
    shape = np.ceil((high - origin) / h).astype(int) + 2
    stencil = vtkPolyDataToImageStencil()
    stencil.SetInputData(mesh)
    stencil.SetOutputSpacing(*h)
    stencil.SetOutputOrigin(*origin)
    stencil.SetOutputWholeExtent(*np.column_stack(
        [np.zeros(3, int), shape - 1]).ravel().tolist())
    image = vtkImageStencilToImage()
    image.SetInputConnection(stencil.GetOutputPort())
    image.SetInsideValue(1)
    image.SetOutsideValue(0)
    image.SetOutputScalarTypeToUnsignedChar()
    image.Update()
    values = vtk_to_numpy(image.GetOutput().GetPointData().GetScalars())
    return values.reshape(shape, order='F').astype(bool)


def _too_thin(V, h, limit):
    """Where V is thinner than limit, sharp edges apart.

    Returns (where, T): a boolean array, and the local thickness up to limit.
    """
    from scipy.ndimage import distance_transform_edt
    T = _local_thickness(V, h, top=limit)
    where = np.zeros_like(V)
    sizes = [float(s) for s in np.unique(T) if s > 0]
    if sizes and sizes[-1] < limit * (1 - SAME_SIZE):
        sizes.append(limit)             # it is thinner everywhere
    for size in sizes[1:]:
        kept = T >= size
        if not kept.any():
            where |= V
            break
        where |= V & (distance_transform_edt(~kept, sampling=h) >
                      EDGE_REACH * size + 0.5 * h.max())
    return where, T


def _least(where, T, h, limit):
    """The least thickness at these places.  Their own rims are thinner still,
    so each place counts as the thickest spot within the reach of an edge."""
    from scipy.ndimage import maximum_filter
    reach = [2 * int(np.ceil(EDGE_REACH * limit / v)) + 1 for v in h]
    return float(maximum_filter(T, reach)[where].min())


def _is_wire(points, sizes, tree):
    """Do the thin voxels around these points spread along a line only?"""
    slim = []
    for at, near in zip(points, tree.query_ball_point(points, 1.5 * sizes)):
        if len(near) > 3:
            spread = np.linalg.eigvalsh(np.cov(tree.data[near].T))
            slim.append(spread[1] / spread[2])
    return bool(slim) and float(np.median(slim)) < WIRE_SLIMNESS


def _thin_features(V, h, limit):
    """Thin places of V as (kind, thickness): 'wall', 'supported wire' or
    'unsupported wire'."""
    from scipy.ndimage import binary_dilation, label
    from scipy.spatial import cKDTree
    where, T = _too_thin(V, h, limit)
    if not where.any():
        return []
    touching = np.ones((3, 3, 3), bool)
    kept = T >= limit * (1 - SAME_SIZE)
    tree = cKDTree(np.argwhere(V & ~kept) * h)
    labels, n = label(where, touching)
    grow = [int(np.ceil(EDGE_REACH * limit / v)) + 2 for v in h]
    features = []
    for i in range(1, n + 1):
        box = tuple(slice(max(0, s.start - g), s.stop + g)
                    for s, g in zip(_bounding_box(labels == i), grow))
        mine = labels[box] == i
        at = np.argwhere(mine)
        at = at[::max(1, len(at) // 100)] + [s.start for s in box]
        if _is_wire(at * h, T[tuple(at.T)].astype(float), tree):
            # Held where it runs into thicker material
            ends = binary_dilation(mine, touching, max(grow)) & kept[box]
            ends = binary_dilation(ends, touching, 2)       # one, if in crumbs
            kind = ('supported wire' if label(ends, touching)[1] > 1
                    else 'unsupported wire')
        else:
            kind = 'wall'
        features.append((kind, _least(mine, T[box], h, limit)))
    return features


def _count_parts(points, faces):
    """Closed shells of a mesh, without those that enclose a cavity."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(points)
    links = coo_matrix((np.ones(2 * len(faces), bool),
                        (faces[:, :2].ravel(), faces[:, 1:].ravel())), (n, n))
    shell = connected_components(links, directed=False)[1][faces[:, 0]]
    a, b, c = (points[faces[:, k]].astype(np.float64) for k in range(3))
    volume = np.bincount(shell, np.einsum('ij,ij->i', a, np.cross(b, c)))
    volume = volume[np.unique(shell)] * np.sign(volume.sum())
    return int(np.count_nonzero(volume > 0))


def _length_check(rule, thickness, limit, h, none=None):
    """Compare a thickness, None for `limit or more`, with a limit."""
    wanted = f">= {limit:.2f} mm"
    if thickness is None:
        return Check(rule, None, limit, True,
                     none or f"{limit:.2f} mm or more", wanted)
    # A thickness is right to about one voxel
    passed = (True if round(thickness, 2) >= limit else
              None if thickness > limit - 1.01 * h.max() else False)
    return Check(rule, thickness, limit, passed,
                 f"{thickness:.2f} mm +- {h.max():.2g}", wanted)


def lint(part, rules, voxel_size=None):
    """Check a part against a vendor's rules, and change nothing.

    Args:
        part: The mesh to upload (PyVista PolyData, in mm), or a VoxelModel,
            which is checked with the mesh of render_surface_mesh().
        rules: VendorRules, such as SHAPEWAYS_STERLING_SILVER.
        voxel_size: For a mesh: the voxels its thickness is measured on.
            Default: a sixth of the thinnest wall. A model is measured on its
            own voxels.

    Returns:
        Report, one Check per rule:

        size         the box around the part, which may lie in the vendor's box
                     any way round along the axes
        closed       no open or non-manifold edge
        min wall     the thinnest wall. Sharp edges don't count.
        supported wire, unsupported wire
                     the thinnest wire held at two ends or more, and the
                     thinnest that is not
        clearance    the narrowest gap, slot or hole
        parts        separate bodies
        file size    of the binary STL file

        A thickness is right to about one voxel, so what is less than that
        under the limit gets passed=None, "LOOK". So does everything that needs
        voxels where the mesh isn't closed. What is a wire and what a wall, and
        which ends hold it, is a guess from the shape.
    """
    from voxelcad.mesh_repair import _welded, closure_report, stl_bytes
    _label()
    if _is_model(part):
        V, h = _load(part, voxel_size)
        mesh = part.render_surface_mesh()
    else:
        h = _voxel_size(rules.min_wall / 6 if voxel_size is None
                        else voxel_size)
        V, mesh = None, part
    n_triangles = mesh.triangulate().n_cells if mesh.n_cells else 0
    if n_triangles == 0:
        raise ValueError("The part is empty: there is nothing to check")
    mesh, faces = _welded(mesh)
    closed = closure_report(mesh)
    if V is None and closed['watertight']:
        V = _voxelize(mesh, h)

    size = np.reshape(mesh.bounds, (3, 2)) @ [-1.0, 1.0]
    text = " x ".join(f"{x:.1f}" for x in size) + " mm"
    checks = [Check(
        'size', tuple(float(x) for x in size), tuple(rules.bbox_max),
        bool(np.all(np.sort(size) <= np.sort(rules.bbox_max) * (1 + 1e-6))),
        text, "<= " + " x ".join(f"{x:g}" for x in rules.bbox_max) + " mm")]
    bad = closed['open_edges'] + closed['nonmanifold_edges']
    checks.append(Check('closed', bad, 0, closed['watertight'],
                        f"{bad} faulty edges", "none"))
    limits = {'min wall': ('wall', rules.min_wall),
              'supported wire': ('supported wire', rules.min_wire_supported),
              'unsupported wire': ('unsupported wire',
                                   rules.min_wire_unsupported)}
    if V is not None:
        V = V[_bounding_box(V)] if V.any() else V
        features = _thin_features(
            np.pad(V, 1), h, max(limit for _, limit in limits.values()))
        for rule, (kind, limit) in limits.items():
            found = [t for k, t in features if k == kind]
            checks.append(_length_check(
                rule, min(found, default=None), limit, h,
                None if kind == 'wall' else "none this thin"))
        room = [int(np.ceil(rules.clearance / v)) + 2 for v in h]
        where, T = _too_thin(~np.pad(V, [(r, r) for r in room]), h,
                             rules.clearance)
        gap = _least(where, T, h, rules.clearance) if where.any() else None
        checks.append(_length_check('clearance', gap, rules.clearance, h))
    else:
        for rule, limit in [*((r, x) for r, (_, x) in limits.items()),
                            ('clearance', rules.clearance)]:
            checks.append(Check(rule, None, limit, None, "the mesh is not closed",
                                f">= {limit:.2f} mm"))
    n = _count_parts(np.asarray(mesh.points), faces)
    checks.append(Check('parts', n, rules.max_parts, n <= rules.max_parts,
                        f"{n}", f"<= {rules.max_parts}"))
    megabytes = stl_bytes(n_triangles) / 1e6
    checks.append(Check(
        'file size', megabytes, rules.max_file_mb,
        megabytes <= rules.max_file_mb, f"{megabytes:.1f} MB",
        f"<= {rules.max_file_mb:g} MB"))
    return Report(rules, tuple(checks))


def fit_to_byte_budget(mesh, max_mb):
    """Decimate a mesh until its binary STL file is max_mb or less.

    In MB of 1000000 bytes.  Do it last, on the finished mesh.  The result is
    closed and keeps its volume to 2%, or this raises BudgetError; see
    voxelcad.mesh_repair.watertight_to_budget() for more choices.
    """
    from voxelcad.mesh_repair import watertight_to_budget
    return watertight_to_budget(mesh, max_mb=max_mb)
