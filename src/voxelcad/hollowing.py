"""Take the inside out of a part: an even shell, with holes to drain it.

The wall
--------
A voxel is taken out if its whole cube lies at least `wall` deep, measured to
the cubes of all empty voxels and to the outside of the grid.  So no wall is
thinner than asked for, at any angle and with voxels of any shape.  Flat walls
along the axes are `wall` thick, rounded up to whole voxels; slanted ones come
out up to about a voxel thicker.

What is left of the cavity is where a ball of `min_cavity` fits.  That keeps
material in cracks that would only hold liquid, and rounds inner corners.

Closed hollows that the part has are filled in first, so that no second skin
grows round them.  One that the cavity reaches joins it.  One that it doesn't
reach stays, and gets a wall to the cavity like any other empty space.

The holes
---------
Liquid leaves a place if there is a way out that never climbs.  Wherever some
would stand, a hole is drilled straight down. Each column of voxels in it ends
at the first space below that is open, and what comes after that stays.  An
arch gets one in each foot.  One hole goes up from the top of each
cavity, for air.

The best hole starts at the lowest place and is short.  But a drill there may
take off what stands on the outside: a spike, a stem, the tip of a cone.  So
each place has a price, in mm: what is drilled away there; ten times as much
for what is slim, where no ball of 1.5 drills fits; and how much higher than
the lowest place it starts.
"""
import warnings

import numpy as np

from voxelcad import mfg

#: Directions that can point down: (axis, whether down is towards high numbers)
DOWN = {sign + name: (axis, sign == '+')
        for axis, name in enumerate('xyz') for sign in '+-'}
#: Voxels that a drill has to be wide, at least
DRILL_VOXELS = 3
#: Liquid left standing is drained from this share of a ball of the drill's
#: diameter on.  Less is a puddle between two voxels.
PUDDLE = 0.5
#: (price of a mm above the lowest place, highest place in drill diameters)
DRAIN, VENT = (2.0, 1.0), (0.5, 3.0)
#: Slim is what is narrower than this many drills, and its price is higher
SLIM, SLIM_PRICE = 1.5, 10.0
#: Pieces of up to this many voxels that come loose are crumbs
CRUMB = 27


# --- the wall ---------------------------------------------------------------

def _deep(V, h, wall):
    """Voxels whose cube is `wall` or more away from all that is empty.

    The gap between two cubes that are n voxels apart along an axis is n - 1
    voxels.  That is the distance between the middles once the empty space has
    grown by one voxel all round, corners included.
    """
    a, dtype = mfg._weights(h)
    wall = min(wall, 2 * float((h * V.shape).max()))
    # In half voxels, squared, as the weights count
    enough = (2 * wall / h.max())**2 * max(a) * (1 - mfg.SAME_SIZE)
    solid = np.pad(V, 1)
    for axis in range(3):
        m = np.moveaxis(solid, axis, 0)
        m[1:-1] = m[:-2] & m[1:-1] & m[2:]
    solid = solid[1:-1, 1:-1, 1:-1]
    top = int(np.ceil(enough)) + 1
    f = np.where(solid, np.int64(top), np.int64(0))
    if top < 2**30:
        f = f.astype(np.int32)
    for axis in range(3):
        mfg._sweep(f, axis, a[axis], 0, 0)
    return f >= enough


# --- the holes --------------------------------------------------------------

def _standing(V, down):
    """A view of V with layers from the lowest to the highest."""
    axis, up_is_low = DOWN[down]
    view = np.moveaxis(V, axis, 0)
    return view[::-1] if up_is_low else view


def _pairs(labels, below, n):
    """Which labels lie on which of the n labels below."""
    both = (labels * np.int64(n + 1) + below).ravel()
    if both.max() < 4 * both.size:
        found = np.flatnonzero(np.bincount(both))
    else:
        found = np.unique(both)
    i, j = np.divmod(found, n + 1)
    return [(a, b) for a, b in zip(i.tolist(), j.tolist()) if a and b]


def _trapped(room, out):
    """Voxels of a closed room from which every way to `out` climbs."""
    label = mfg._label()
    parent = [0]                    # 0 is the way out

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        i, j = root(i), root(j)
        parent[max(i, j)] = min(i, j)

    trapped = np.zeros_like(room)
    below, n_below = None, 0        # labels of the layer before
    for k, layer in enumerate(room):
        labels, n = label(layer)
        first = len(parent) - 1     # label i of this layer is first + i
        parent.extend(range(first + 1, first + n + 1))
        if n and n_below:
            for i, j in _pairs(labels, below, n_below):
                join(first + i, first - n_below + j)
        if n and out[k].any():
            for i in np.flatnonzero(np.bincount(labels[out[k]])).tolist():
                if i:
                    join(first + i, 0)
        trapped[k] = np.array([False] + [root(first + i) != 0
                                         for i in range(1, n + 1)])[labels]
        below, n_below = labels, n
    return trapped


class _Drill:
    """A round drill of some voxels, upright in standing layers.

    As wide as asked for or a little wider: an odd number of voxels.
    """

    def __init__(self, diameter, h):
        around = [int(np.ceil((diameter / v * (1 - mfg.SAME_SIZE) - 1) / 2))
                  for v in h[1:]]
        radius = max((n + 0.5) * v for n, v in zip(around, h[1:]))
        reach = [int(radius / v * (1 + mfg.SAME_SIZE)) for v in h[1:]]
        x, y = np.ogrid[-reach[0]:reach[0] + 1, -reach[1]:reach[1] + 1]
        aside = np.hypot(x * h[1], y * h[2])
        disc = aside <= radius * (1 + mfg.SAME_SIZE)
        self.disc = disc
        self.diameter = diameter
        self.reach = reach
        self.h = h
        self.smallest = PUDDLE * np.pi / 6 * diameter**3 / h.prod()

    def fits(self, layer):
        """Middles around which the whole disc is filled."""
        from scipy.ndimage import binary_erosion
        return binary_erosion(layer, self.disc)

    def place(self, pool, room, other, slim, price):
        """The best hole down from a pool, or None if there is no room.

        other: open space that is not this room. slim: what to go round.
        price: DRAIN or VENT.

        Returns (layer, x, y, lengths, lowest, off): the hole starts below
        `layer`; `lengths` has one for each voxel of the disc; `lowest` is the
        lowest layer with room for a hole, and `off` the mean length of what
        it takes off something slim.
        """
        from scipy.ndimage import (center_of_mass, correlate,
                                   distance_transform_edt)
        high, most = price
        layers = np.flatnonzero(pool.any(axis=(1, 2)))
        best, lowest, cheapest = None, None, np.inf
        same = self.h[0] / 2           # closer prices are rounding
        # Of a hole down to open space from each column: all, and what is slim
        long, thin = np.zeros((2,) + room.shape[1:])
        mean = self.disc / self.disc.sum()
        for k in range(layers[-1] + 1 if len(layers) else 0):
            if k:
                long += 1
                thin += slim[k - 1]
                long[other[k - 1]] = thin[other[k - 1]] = 0
            if k < layers[0]:
                continue
            if lowest is not None:
                up = (k - lowest) * self.h[0]
                # No hole is shorter than a voxel
                if (up > most * self.diameter
                        or up * high + self.h[0] >= cheapest):
                    break
            at = self.fits(room[k]) & pool[k]
            if not at.any():
                continue
            if lowest is None:
                lowest = k
            cost = (correlate(long + SLIM_PRICE * thin, mean, mode='constant')
                    + (k - lowest) * high) * self.h[0]
            least = cost[at].min()
            if least >= cheapest - same:
                continue
            cheapest = least
            at &= cost <= least + same
            aside = distance_transform_edt(np.pad(room[k], 1),
                                           sampling=self.h[1:])[1:-1, 1:-1]
            at &= aside >= aside[at].max() * (1 - mfg.SAME_SIZE)
            middle = center_of_mass(room[k])
            x, y = min(np.argwhere(at).tolist(), key=lambda p: sum(
                ((i - m) * v)**2 for i, m, v in zip(p, middle, self.h[1:])))
            rx, ry = self.reach
            here = np.s_[x - rx:x + rx + 1, y - ry:y + ry + 1]
            best = (k, x, y, long[here].astype(int) * self.disc, lowest,
                    thin[here][self.disc].mean())
        return best

    def cut(self, V, hole, value):
        """Set the voxels of a hole."""
        k, x, y, lengths = hole[:4]
        rx, ry = self.reach
        here = V[:k, x - rx:x + rx + 1, y - ry:y + ry + 1]
        here[np.arange(k, 0, -1)[:, None, None] <= lengths] = value


def _drains(room, other, slim, drill):
    """Holes down that leave no more than puddles standing in a room."""
    label = mfg._label()
    out = np.zeros_like(room)
    done = np.zeros_like(room)      # puddles below a hole that went aside
    holes = []
    while True:
        trapped = _trapped(room, out) & ~done
        pools, n = label(trapped)
        sizes = np.bincount(pools.ravel(), minlength=n + 1)
        found = []
        for i in range(1, n + 1):
            if sizes[i] >= drill.smallest:
                pool = pools == i
                hole = drill.place(pool, room, other, slim, DRAIN)
                if hole is not None:
                    found.append(hole)
                    k, x, y, _, lowest, _ = hole
                    if k > lowest:
                        basin, _ = label(pool[:k + 1])
                        done[:k] |= (basin == basin[k, x, y])[:k]
        if not found:
            return holes
        for hole in found:
            # All that the drill passes, and the disc it starts from
            k, x, y = hole[:3]
            drill.cut(out, (k + 1, x, y, drill.disc * (k + 1)), True)
        holes += found


# --- the part ---------------------------------------------------------------

def hollow(part, wall, drain_dia, down='-z', min_cavity=None, voxel_size=None):
    """Take out the inside of a part, and drill holes to drain it.

    Saves resin, powder or metal. The shape outside stays, but for the holes.

    Args:
        part: VoxelModel, or a 3D boolean array, True where solid. Closed
            hollows that it has become part of the cavity if that reaches
            them, and stay as they are if not.
        wall: Thickness to leave, in mm. No wall gets thinner than this; they
            are whole voxels, and slanted ones up to about a voxel thicker.
        drain_dia: Least diameter of the holes, in mm; they are up to two
            voxels wider. None drills none and leaves the cavities closed, to
            cut your own or to print without.
        down: Where liquid runs to, '-z' by default: '-x', '+x', '-y', '+y',
            '-z' or '+z'. Each cavity gets a hole at every place where liquid
            would stand, and one at its top for air.
        min_cavity: What a ball of this diameter can't reach stays solid. By
            default the larger of wall and drain_dia; a cavity with holes is
            at least two voxels wider than they are.
        voxel_size: Of an array: one length, or three.

    Returns:
        (hollowed, stats): a part as the one given, model or array, and a dict:

        saved_fraction: share of the solid that is gone, holes included
        cavities: how many there are. 0 if the part is too thin: it comes back
            as it was
        holes: a dict for each, with its kind, 'drain' or 'vent', the middle
            of its outer end as [x, y, z] `at`, and its `length` there. Of an
            array, `at` counts from the corner of the first voxel
        left_fraction: share of the cavities from which liquid can't run out,
            in puddles too small for a hole; 1 without holes
    """
    if not isinstance(down, str) or down not in DOWN:
        raise ValueError(f"down must be one of {', '.join(sorted(DOWN))}, "
                         f"got {down!r}")
    model = mfg._is_model(part)
    asked = mfg._length(wall, "wall")
    V, h = mfg._load(part, voxel_size, "part")
    wall = mfg._as_asked(part, asked)
    least = wall
    if drain_dia is not None:
        drain_dia = mfg._length(drain_dia, "drain_dia")
        across = np.delete(h, DOWN[down][0]).max()
        if drain_dia < DRILL_VOXELS * across * (1 - mfg.SAME_SIZE):
            raise ValueError(
                f"drain_dia={drain_dia:g} is less than {DRILL_VOXELS} voxels "
                f"of {across:g} mm, too few for a round hole. Use smaller "
                f"voxels or a wider hole")
        least = max(wall, drain_dia)
    if min_cavity is not None:
        least = mfg._length(min_cavity, "min_cavity")
    if drain_dia is not None:
        least = max(least, drain_dia + 2 * h.max())

    V = V.copy()
    before = int(np.count_nonzero(V))
    stats = {'saved_fraction': 0.0, 'cavities': 0, 'holes': [],
             'left_fraction': 0.0}
    box = mfg._bounding_box(V)
    if box is not None:
        _hollow(V[box], h, wall, least, drain_dia, down, stats,
                [s.start for s in box])
        stats['saved_fraction'] = 1 - int(np.count_nonzero(V)) / before
    if not model:
        return V, stats
    from voxelcad.voxel_model import VoxelModel
    corner = part.grid.box()[0]
    for hole in stats['holes']:
        hole['at'] = [float(c + v) for c, v in zip(corner, hole['at'])]
    return VoxelModel(grid=part.grid, voxel_data=V), stats


def _tidy(V, pieces, label):
    """Take out the crumbs that came loose.  pieces: the labels before.

    Returns whether anything larger than a crumb came off a piece.
    """
    parts, n = label(V)
    sizes = np.bincount(parts.ravel(), minlength=n + 1)
    _, first = np.unique(parts, return_index=True)
    came_from = pieces.ravel()[first] if parts[V].size else first
    came_from = dict(zip(np.unique(parts).tolist(), came_from.tolist()))
    largest = {}
    for i in range(1, n + 1):
        k = came_from[i]
        if k not in largest or sizes[i] > sizes[largest[k]]:
            largest[k] = i
    loose = np.ones(n + 1, dtype=bool)
    loose[[0] + list(largest.values())] = False
    broken = bool((loose & (sizes > CRUMB)).any())
    loose &= sizes <= CRUMB
    if loose.any():
        V &= ~loose[parts]
    return broken


def _hollow(V, h, wall, least, drain_dia, down, stats, start):
    """Hollow V, whose first voxel is at `start`, and fill in the stats."""
    from scipy.ndimage import find_objects
    label = mfg._label()
    pieces, _ = label(V)
    sealed = mfg._sealed(V, label)
    joins = sealed
    while True:
        inner = mfg._open(_deep(V | joins, h, wall), h, least, False)
        # With what was hollow before, where the two meet
        rooms, n = label(inner | joins)
        met = np.zeros(n + 1, dtype=bool)
        met[np.unique(rooms[inner])] = True
        met[0] = False
        if met[1:].all():
            break
        # The others stay, and need a wall of their own
        joins = joins & met[rooms]
    new = met
    whole = V | sealed
    V &= ~inner
    if drain_dia is None or not new.any():
        _tidy(V, pieces, label)
        stats['cavities'] = int(new.sum())
        stats['left_fraction'] = float(new.any())
        return

    axis = DOWN[down][0]
    turned = [axis] + [i for i in range(3) if i != axis]
    drill = _Drill(drain_dia, h[turned])
    slim = whole & ~mfg._open(whole, h, SLIM * drain_dia, False)
    slim = _standing(slim, down)
    solid, standing = _standing(V, down), _standing(rooms, down)
    # Closed hollows in the walls are no way out
    open_ = ~solid & ~_standing(sealed & ~joins, down)
    before = open_ & (standing == 0)
    cuts = []
    for i, where in enumerate(find_objects(standing), 1):
        if not new[i]:
            continue
        # The room with a margin, and all that is above and below it
        column = (slice(None),) + tuple(
            slice(max(0, w.start - 3), w.stop + 3) for w in where[1:])
        room = standing[column] == i
        other = open_[column] & ~room
        drains = _drains(room, other, slim[column], drill)
        if not drains:              # no place wide enough: as it was
            new[i] = False
            continue
        # The top, upside down
        vent = drill.place(room[::-1], room[::-1], other[::-1],
                           slim[column][::-1], VENT)
        cuts.append((column, drains, vent))
    V |= inner & ~new[rooms]
    taken_off = 0
    for column, drains, vent in cuts:
        for view, holes, kind in ((solid[column], drains, 'drain'),
                                  (solid[column][::-1], [vent], 'vent')):
            for hole in holes:
                drill.cut(view, hole, False)
                k, x, y, lengths, _, off = hole
                length = int(lengths[drill.reach[0], drill.reach[1]])
                taken_off = max(taken_off, off)
                k -= length                     # the face where it comes out
                at = [None, x + column[1].start + 0.5,
                      y + column[2].start + 0.5]
                upside = (kind == 'vent') != DOWN[down][1]
                at[0] = len(solid) - k if upside else k
                place = np.empty(3)
                place[turned] = at
                stats['holes'].append({
                    'kind': kind,
                    'at': ((place + start) * h).tolist(),
                    'length': float(length * h[axis])})
    if not cuts:
        return
    stats['cavities'] = len(cuts)
    if _tidy(V, pieces, label):
        warnings.warn("The holes cut the part into pieces. Use a smaller "
                      "drain_dia or another direction for down",
                      stacklevel=3)
    elif taken_off * h[axis] > wall / 2:
        warnings.warn("A hole takes off something that sticks out, and there "
                      "was no better place. Use a smaller drain_dia or "
                      "another direction for down", stacklevel=3)
    # What stays, in the part as it is now
    void = np.pad(~solid, 1, constant_values=True)
    out = np.ones_like(void)
    out[1:-1, 1:-1, 1:-1] = before      # a bowl may hold what it held before
    stays = _trapped(void, out)[1:-1, 1:-1, 1:-1]
    made = new[standing]
    stats['left_fraction'] = float(np.count_nonzero(stays & made)
                                   / np.count_nonzero(made))
