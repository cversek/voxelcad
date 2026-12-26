"""Can this part be made?  Wall thickness, thin walls, casting, pore sizes.

What is measured
----------------
The *local thickness* at a voxel is the diameter of the largest ball that lies
inside the solid and contains the voxel, rounded down to a size that a wall can
have: whole voxels.  A ball has room up to the middle of the nearest empty
voxel, so it can be nearly a voxel wider than the size it counts as, and all of
it counts.  Local thickness is not the distance to the
surface: that is small at the skin of any wall, however thick the wall is.

The ball of diameter d is a set of voxels: those whose centres lie within d/2
of the ball's centre.  Along each axis the centre is on a voxel or halfway
between two, and the ball is at least d wide, counted in whole voxels.  So

- a wall n voxels thick along an axis measures exactly n voxels, odd or even;
- thicknesses are whole numbers of voxels.  Oblique walls are right to about
  one voxel, small round parts can read 1.6 voxels low (tested, not proved);
- a sharp edge is thin.  No large ball reaches into the corner of a cube: the
  last voxel there measures 3 voxels at most, however large the cube.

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
import warnings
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
            advice = ("The solid is an array and must have the same one."
                      if name == "envelope"
                      else "Leave it None to use the model's own.")
            raise ValueError(
                f"voxel_size={voxel_size} is not the voxel size of {name}, "
                f"{own.tolist()}. {advice}")
        return V, own
    V = np.asarray(voxels)
    if V.ndim != 3:
        raise ValueError(f"{name} must be a 3D boolean array or a VoxelModel, "
                         f"got an array of shape {V.shape}")
    if V.dtype.kind in 'fc' and not np.isfinite(V).all():
        raise ValueError(f"{name} has values that are nan or infinite, which "
                         f"are neither solid nor empty")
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


def _as_asked(part, size):
    """A length in the voxels the part was asked for.  Its real ones are a
    little smaller where its size is no whole number of them, and a wall of six
    asked ones is still six real ones."""
    grid = getattr(part, 'grid', None)
    if grid is None:
        return size
    return size * float(np.min(grid.voxel_size_vector
                               / np.asarray(grid.voxel_size, dtype=float)))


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

    Also when only a smaller one was asked for: whatever this one covers lies
    in a ball of at least that size.  So a part that is opened for one size
    keeps what it keeps for a larger one.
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
    enough are removed as well. The voxels kept along those edges measure less
    than min_wall in measure_wall_thickness(), which goes by balls, and
    sub_spec_after counts by boxes too: it is 0.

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
        retained_fraction: solid that is left. Look at it even if one piece is
            left: a lattice can go altogether and leave its solid base
        largest_component_before, largest_component_fraction: the largest
            connected piece as a share of the solid, of the input and of the
            result. If it drops, the opening has cut the part into pieces.
    """
    chessboard = _metric(distance)
    min_wall = _as_asked(voxels, _length(min_wall, "min_wall"))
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

def _holds(grid, box, h):
    """Whether a grid reaches as far as a box, to half a voxel."""
    (low, high), (low2, high2) = grid.box(), box
    return np.all(low2 >= low - h / 2) and np.all(high2 <= high + h / 2)


def _load_porous(solid, envelope, voxel_size):
    """Return (solid, interior void, voxel size, own).

    own cuts the voxels of the solid out of the arrays: those of a boolean
    leave out empty space that its operands reach into.
    """
    S, h = _load(solid, voxel_size, "solid")
    own = np.s_[:, :, :]
    if _is_model(solid) and _is_model(envelope):
        # The part itself: the room around it can be larger than ours
        ours, theirs = solid.grid, envelope._own_box()
        if not _holds(ours, theirs, h):
            whole, start = ours._part_of or (ours, None)
            if not _holds(whole, theirs, h):
                raise ValueError(
                    "The envelope is larger than the grid of the solid, so "
                    "part of the void would not be seen. Make the solid on a "
                    "grid that holds the envelope, or pass two arrays.")
            ours, inner = whole, S
            own = tuple(slice(a, a + n) for a, n in zip(start, S.shape))
            S = np.zeros(whole.res_vector.astype(int), dtype=bool)
            S[own] = inner
        packed = envelope.render_on_grid(ours)
        E = np.unpackbits(packed)[:S.size].reshape(S.shape, order='F')
        E = E.astype(bool)
    else:
        E, _ = _load(envelope, voxel_size if _is_model(envelope) else h,
                     "envelope")
    if E.shape != S.shape:
        raise ValueError(f"solid and envelope must have the same shape, got "
                         f"{S.shape} and {E.shape}")
    if not E.any():
        raise ValueError("The envelope is empty")
    void = E & ~S
    if not void.any():
        warnings.warn("There is no void in the envelope to look at: the part "
                      "has no pores, or the envelope lies inside it",
                      stacklevel=3)
    return S, void, h, own


def _reached(S, h, size, label):
    """(reached, fits): voxels that a ball of diameter `size` covers.

    reached  coming from outside. The ball starts outside the grid, moves from
             voxel to voxel along the axes and never overlaps the solid;
    fits     wherever it has room, whether it can get there or not.
    """
    if size > max(n * v for n, v in zip(S.shape, h)) * (1 + SAME_SIZE):
        return np.zeros_like(S), np.zeros_like(S)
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
    shut_in = []        # the balls that have room and no way in

    def balls():
        for half, room in _rooms(free, a, dtype, most**2 * max(a),
                                 open_outside=True):
            labels, _ = label(room > _ball(sizes[i], half, h, a)[1])
            # The corner of the padding is outside, with room for every ball
            outside = labels == labels[0, 0, 0]
            shut_in.append((half, _largest(room, (labels > 0) & ~outside)))
            del labels
            yield half, _largest(room, outside)

    inner = tuple(slice(p, p + n) for p, n in zip(pad, S.shape))
    fits = reached = _covered(balls(), a)[inner]
    elsewhere = _covered(shut_in, a)
    if elsewhere is not None:
        fits = reached | elsewhere[inner]
    if reach > FIRST_REACH:
        # The same from one range to the next: what the largest ball of the
        # range before cannot reach or cover, this one cannot either
        before = _reached(S, h, smaller, label)
        reached, fits = reached & before[0], fits & before[1]
    return reached, fits


def _sealed(S, label):
    """The void with no way out at all, for a ball of any size."""
    labels, _ = label(~np.pad(S, 1))
    inside = labels[1:-1, 1:-1, 1:-1]
    return (inside > 0) & (inside != labels[0, 0, 0])


def plaster_flow_check(solid, envelope, voxel_size, plaster_dia,
                       return_map=False):
    """How much of the interior void can the casting plaster not reach?

    A ball of plaster_dia comes from outside and moves through the void. What
    it cannot cover, because it is sealed off or behind a throat that is too
    narrow, is trapped. A throat of exactly plaster_dia lets it pass, one a
    voxel narrower does not. Void that is narrower than the ball is trapped
    too, also the last bit of a sharp inner corner.

    So there are two kinds of trapped void. Where the ball has room but no way
    in it is *blocked*: that is a pocket the plaster leaves empty, and what
    makes a casting fail. So is a cavity that is sealed all around, however
    fine. Where the void is open but the ball never fits it is *narrow*: every
    lattice has some of that in its corners.

    A voxel is solid at its middle. Detail of about one voxel is not judged
    reliably: the ball may pass a corner it would touch.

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
        100 when there is no void), and blocked_pct and narrow_pct, which add
        up to trapped_pct. With return_map also `trapped` and `blocked`,
        boolean arrays of the voxels of the solid. A blocked_pct of 0 means
        that no pocket stays empty; a high narrow_pct, that much of the void is
        finer than the plaster, and may stay empty too.
    """
    plaster_dia = _as_asked(solid, _length(plaster_dia, "plaster_dia"))
    label = _label()
    S, void, h, own = _load_porous(solid, envelope, voxel_size)
    trapped, blocked = np.zeros_like(S), np.zeros_like(S)
    pct = blocked_pct = 0.0
    if void.any():
        box = _bounding_box(S | void)
        reached, fits = _reached(S[box], h, plaster_dia, label)
        trapped[box] = void[box] & ~reached
        blocked[box] = trapped[box] & (fits | _sealed(S[box], label))
        pct, blocked_pct = (100.0 * np.count_nonzero(m) / np.count_nonzero(void)
                            for m in (trapped, blocked))
    result = {'trapped_pct': float(pct), 'accessible_pct': 100.0 - float(pct),
              'blocked_pct': float(blocked_pct),
              'narrow_pct': float(pct) - float(blocked_pct)}
    if return_map:
        result['trapped'], result['blocked'] = trapped[own], blocked[own]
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
    _, void, h, _ = _load_porous(solid, envelope, voxel_size)
    sizes = np.sort(_local_thickness(void, h)[void])
    if len(sizes) == 0:
        return {'median': 0.0, 'p5': 0.0, 'max': 0.0}

    def percentile(q):
        # A size that occurs, not a mean of two
        return float(sizes[max(0, int(np.ceil(q * len(sizes))) - 1)])

    return {'median': percentile(0.5), 'p5': percentile(0.05),
            'max': float(sizes[-1])}


# --- a vendor's rules -------------------------------------------------------

#: How exactly a length is known where the mesh is flat, in mm: what is written
#: as 0.60 in a drawing comes out of a file as 0.5999998.
SAME_LENGTH = 1e-4
#: Rays right through the part that look for shells that cross.
SHELL_STARTS = 5000
#: Flat places narrower than this share of the least limit are no features: 0.015 mm
#: for silver.  Decimation leaves such folds.
DETAIL = 0.05
#: Places too thin for a wall and for a wire that are told apart.
MOST_FAILURES = 20_000


@dataclass(frozen=True)
class VendorRules:
    """What a print or cast service accepts.  Lengths in mm.

    min_wire_supported is for a wire held at two ends or more, and
    min_wire_unsupported for one that sticks out.  max_file_mb counts MB of
    1000000 bytes.  shrink_pct is for your own allowance: lint() does not
    look at it.  source says where the numbers were read, and when.  bbox_min
    is the least size a part must have, None for no such rule.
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
    bbox_min: tuple = None


#: For the natural finish.  The polished ones need walls of 0.8 mm:
#: dataclasses.replace(SHAPEWAYS_STERLING_SILVER, min_wall=0.8).
#: Two parts may share a file only if they are identical, which is not checked.
#: Their help pages say 64 MB and 1 million triangles; that many are 50 MB.
SHAPEWAYS_STERLING_SILVER = VendorRules(
    name="Shapeways, 925 sterling silver, natural finish",
    min_wall=0.6, min_wire_unsupported=1.0, min_wire_supported=0.8,
    clearance=0.3, bbox_max=(89.0, 89.0, 100.0), max_parts=2,
    max_file_mb=50.0, shrink_pct=3.0,
    source="https://www.shapeways.com/materials/silver-925, 2026-12-23",
    bbox_min=(2.4, 2.4, 0.6))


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


def _shells(n_points, faces):
    """The number of the connected shell each triangle belongs to."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    links = coo_matrix((np.ones(2 * len(faces), bool),
                        (faces[:, :2].ravel(), faces[:, 1:].ravel())),
                       (n_points, n_points))
    return connected_components(links, directed=False)[1][faces[:, 0]]


def _count_parts(points, faces):
    """Shells of a mesh, without those that enclose a cavity.

    Each volume is measured from the shell's own middle: from the origin, that
    of an open one could have either sign, depending on where it lies.
    A flat one has none, and is no cavity.
    """
    shell = _shells(len(points), faces)
    corners = points[faces].astype(np.float64)
    count = 3 * np.maximum(np.bincount(shell), 1)
    middle = np.stack([np.bincount(shell, corners[:, :, k].sum(axis=1)) / count
                       for k in range(3)], axis=1)
    a, b, c = (corners[:, k] - middle[shell] for k in range(3))
    normal = np.cross(b - a, c - a)
    volume = np.bincount(shell, np.einsum('ij,ij->i', a, normal))
    # By area, so that a finer mesh of the same shell has the same size
    size = np.bincount(shell, np.linalg.norm(a, axis=1)
                       * np.linalg.norm(normal, axis=1))
    here = np.unique(shell)
    volume = volume[here] * np.sign(volume.sum())
    return int(np.count_nonzero(volume > -1e-5 * size[here]))


def _length_check(rule, chords, limit, enough=None):
    """Compare the thinnest places with a limit.

    enough is for a rule with two limits: from there on it holds in any case,
    and between the two only a person can tell.
    """
    enough = limit if enough is None else enough
    wanted = f">= {limit:.2f} mm" + (
        f", free {enough:.2f}" if enough > limit else "")
    if not len(chords):
        return Check(rule, None, limit, True, "none this thin", wanted)
    length, slack = chords.length, chords.slack
    k = int(np.argmin(length))
    least, off = float(length[k]), float(slack[k])
    passed = True
    if np.any(length < enough + slack - SAME_LENGTH):
        passed = None
    if np.any(length < limit - slack - SAME_LENGTH):
        passed = False
    # 0.598 is not to be printed as 0.60 and then fail
    misleads = round(least, 2) >= limit > least + SAME_LENGTH
    digits = 3 if misleads else 2
    found = f"{least:.{digits}f} mm" if least >= 0.01 else f"{least:.1g} mm"
    if passed is None and limit <= least and enough > limit:
        found += ", both ends held?"
    elif off >= 0.0005:
        found += f" +- {off:.1g}"
    return Check(rule, least, limit, passed, found, wanted)


def _shells_check(surface, odd):
    """Do all shells face outwards, and none cross?  Returns what is wrong."""
    if not surface.alike:
        return "some face the wrong way"
    shell = _shells(len(surface.points), surface.faces)
    starts = surface.corners.mean(axis=1)
    # Large triangles first: a start near a corner may lie in the next face
    sure = np.flatnonzero(~surface.fold)
    order = sure[np.argsort(-surface.longest[sure], kind='stable')]
    _, first = np.unique(shell[order], return_index=True)
    some = np.unique(np.concatenate([order[first],
                                     sure[::len(sure) // SHELL_STARTS + 1]]))
    cross = "shells cross" if shell.max() > shell.min() else "it crosses itself"
    wrong = surface.inside_out(starts[some], surface.normals[some])
    if wrong.any():
        each = np.bincount(shell[some]), np.bincount(shell[some], wrong)
        whole = np.any((each[0] > 0) & (each[1] == each[0]))
        return "a shell is inside out" if whole else cross
    if surface.shells_cross(shell):
        return "shells cross"
    odd = odd[::len(odd) // SHELL_STARTS + 1]
    if len(odd) and surface.inside_out(odd[:, :3], odd[:, 3:]).any():
        return cross
    return None


def lint(part, rules):
    """Check a part against a vendor's rules, and change nothing.

    Args:
        part: The mesh to upload (PyVista PolyData, in mm), or a VoxelModel,
            which is checked with the mesh of render_surface_mesh().
        rules: VendorRules, such as SHAPEWAYS_STERLING_SILVER.

    Returns:
        Report, one Check per rule:

        size         the box around the part, which may lie in the vendor's box
                     any way round along the axes
        least size   the same against the smallest box, if there is one
        closed       no open or non-manifold edge
        shells       all face outwards, and none cross or overlap
        min wall     the thinnest wall. Sharp edges don't count.
        wire         the thinnest wire. Under the limit for a supported wire it
                     fails. Up to the limit for an unsupported one it is left
                     open, "LOOK": whether both ends are held is for you to see.
        clearance    the narrowest gap, slot or hole
        parts        separate bodies
        file size    of the binary STL file

    Thickness is measured with rays from one side of the mesh to the other, and
    is as exact as the mesh. Every triangle sends some, and large ones are cut
    up first, so that any round patch of surface as wide as the limit holds a
    start. They are cut into about 2 million at most. On more than 17000 mm^2
    of flat surface the patch for a clearance of 0.3 mm is wider: 0.5 mm on the
    largest block the silver preset allows.

    passed=None, "LOOK", is for what can't be decided: a thickness closer to the
    limit than the facets of the mesh allow, and any thickness where the mesh
    isn't closed or its shells are wrong.
    """
    from voxelcad.mesh_repair import _welded, closure_report, stl_bytes
    _label()
    mesh = part.render_surface_mesh() if _is_model(part) else part
    n_triangles = mesh.triangulate().n_cells if mesh.n_cells else 0
    if n_triangles == 0:
        raise ValueError("The part is empty: there is nothing to check")
    mesh, faces = _welded(mesh)
    closed = closure_report(mesh)

    size = np.reshape(mesh.bounds, (3, 2)) @ [-1.0, 1.0]
    text = " x ".join(f"{x:.1f}" if x >= 0.1 else f"{x:.1g}"
                      for x in size) + " mm"
    checks = []
    for rule, box, sense in (('size', rules.bbox_max, 1),
                             ('least size', rules.bbox_min, -1)):
        if box is not None:
            fits = np.sort(size) * sense <= np.sort(box) * (sense + 1e-6)
            checks.append(Check(
                rule, tuple(float(x) for x in size), tuple(box),
                bool(np.all(fits)), text, ("<= " if sense > 0 else ">= ")
                + " x ".join(f"{x:g}" for x in box) + " mm"))
    bad = closed['open_edges'] + closed['nonmanifold_edges']
    checks.append(Check('closed', bad, 0, closed['watertight'],
                        f"{bad} faulty edges", "none"))
    wires = sorted((rules.min_wire_supported, rules.min_wire_unsupported))
    trouble = "the mesh is not closed"
    if closed['watertight']:
        trouble, walls, wire, gaps = _measure(mesh, faces, rules, wires)
        checks.append(Check('shells', trouble, None, None if trouble else True,
                            trouble or "sound", "facing out, apart"))
    if trouble is None:
        checks += [_length_check('min wall', walls, rules.min_wall),
                   _length_check('wire', wire, *wires),
                   _length_check('clearance', gaps, rules.clearance)]
    else:
        for rule, limit in (('min wall', rules.min_wall), ('wire', wires[0]),
                            ('clearance', rules.clearance)):
            checks.append(Check(rule, None, limit, None, "not measured",
                                f">= {limit:.2f} mm"))
    n = _count_parts(np.asarray(mesh.points), faces)
    # Bodies that overlap may be one part
    checks.append(Check('parts', n, rules.max_parts, n <= rules.max_parts or (
        None if trouble and "cross" in trouble else False),
        f"{n}", f"<= {rules.max_parts}"))
    megabytes = stl_bytes(n_triangles) / 1e6
    checks.append(Check(
        'file size', megabytes, rules.max_file_mb,
        megabytes <= rules.max_file_mb, f"{megabytes:.1f} MB",
        f"<= {rules.max_file_mb:g} MB"))
    return Report(rules, tuple(checks))


def _measure(mesh, faces, rules, wires):
    """(what is wrong with the shells, chords through walls, through wires and
    through gaps)"""
    from voxelcad._mesh_rays import (Surface, are_wires, thin_places,
                                     widths_of_wires)
    least = min((x for x in (rules.min_wall, *wires, rules.clearance) if x > 0),
                default=0.0)
    surface = Surface(mesh, faces, detail=DETAIL * least)
    if surface.skin > 0.02 * least > 0:
        return "too far from the origin", None, None, None
    solid, odd = thin_places(surface, [rules.min_wall, *wires])
    gaps, odd_too = thin_places(surface, [rules.clearance], outside=True)
    trouble = _shells_check(surface, np.vstack([odd, odd_too]))
    if trouble:
        return trouble, None, None, None
    # Wire or wall, this fails.  Where it is much, a part of it tells enough.
    thin = np.flatnonzero(solid.length < min(rules.min_wall, *wires))
    if len(thin) > MOST_FAILURES:
        thin = thin[np.argsort(solid.length[thin], kind='stable')]
        solid = solid[np.setdiff1d(np.arange(len(solid)), np.delete(
            thin, slice(None, None, len(thin) // MOST_FAILURES + 1)))]
    wire = are_wires(surface, solid, max(wires))
    return trouble, solid[~wire], widths_of_wires(surface, solid[wire]), gaps


def fit_to_byte_budget(mesh, max_mb):
    """Decimate a mesh until its binary STL file is max_mb or less.

    In MB of 1000000 bytes.  Do it last, on the finished mesh.  The result is
    closed and keeps its volume to 2%, or this raises BudgetError; see
    voxelcad.mesh_repair.watertight_to_budget() for more choices.
    """
    from voxelcad.mesh_repair import watertight_to_budget
    return watertight_to_budget(mesh, max_mb=max_mb)
