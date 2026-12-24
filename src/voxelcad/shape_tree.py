"""The shape of a part as functions, for `exact=True`.

A primitive is bounded by a few smooth surfaces: a cylinder by its side and two
planes.  Each surface is a function that is negative on the side of the solid,
positive on the other, and near the surface about the distance to it.  Inside a
primitive all of its functions are negative, so the largest one tells in from
out.  Booleans take the smaller or the larger of two values, and so tell not
only where the part ends, but which of all the surfaces ends it there.

What has no function, such as an array of voxels, is a `Voxels` leaf: it tells
in from out, roughly, and its surface can't be moved to.
"""
import numpy as np

#: Points looked at together: neighbors, so that only shapes near them count
CHUNK = 1 << 14


def _length(vectors):
    return np.sqrt(np.einsum('...i,...i->...', vectors, vectors))


class Leaf:
    """Smooth surfaces around a solid, and where that lies in the part."""

    #: Whether points can be moved onto the surfaces
    exact = True
    n_surfaces = 1
    #: Which of the surfaces are planes
    flat = (False,)
    #: Inverse of the placement: from the part's coordinates to the leaf's own
    to_own = np.eye(4)
    #: Box around the solid, in its own coordinates; None if it has no end
    box = None
    #: Smallest slope to divide a value by.  A wavy function is flat where it
    #: is largest, far from its surface, and no value there is a distance
    least_slope = 1e-12

    def surfaces(self, points):
        """Values (n_surfaces, n) and gradients (n_surfaces, n, 3), in the
        leaf's own coordinates."""
        raise NotImplementedError

    def placed(self, to_own):
        """The leaf, moved: to_own leads from the new place to the present."""
        import copy
        moved = copy.copy(self)
        moved.to_own = self.to_own @ to_own
        return moved

    def at(self, points):
        """As surfaces(), in the coordinates of the part, about distances."""
        turn = self.to_own[:3, :3]
        value, own = self.surfaces(points @ turn.T + self.to_own[:3, 3])
        gradient = own @ turn
        slope = _length(gradient)
        flat = self.least_slope / np.maximum(_length(own), 1e-300)
        slope = np.where(slope > 0, slope * np.maximum(flat, 1), 1.0)
        return value / slope, gradient / slope[..., None]

    def world_box(self):
        """Box around the solid in the part: two corners, or None."""
        if self.box is None:
            return None
        low, high = self.box
        corners = np.array([[(low, high)[i][0], (low, high)[j][1],
                             (low, high)[k][2]]
                            for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        back = np.linalg.inv(self.to_own)
        corners = corners @ back[:3, :3].T + back[:3, 3]
        return corners.min(axis=0), corners.max(axis=0)


class Box(Leaf):
    n_surfaces = 6
    flat = 6 * (True,)

    def __init__(self, low, high):
        self.box = (np.array(low, dtype=float), np.array(high, dtype=float))

    def surfaces(self, points):
        low, high = self.box
        value = np.concatenate([(points - high).T, (low - points).T])
        slope = np.concatenate([np.eye(3), -np.eye(3)])[:, None]
        return value, np.broadcast_to(slope, (6, len(points), 3))


class Ball(Leaf):
    def __init__(self, center, r):
        self.center, self.r = np.array(center, dtype=float), float(r)
        self.box = (self.center - self.r, self.center + self.r)

    def surfaces(self, points):
        out = points - self.center
        far = np.sqrt(np.einsum('ij,ij->i', out, out))
        return ((far - self.r)[None],
                (out / np.maximum(far, 1e-300)[:, None])[None])


class Cone(Leaf):
    """A cylinder, or a cone cut off at both ends, along z."""
    n_surfaces = 3
    flat = (False, True, True)

    def __init__(self, center, h, r1, r2):
        self.center, self.h = np.array(center, dtype=float), float(h)
        self.r1, self.r2 = float(r1), float(r2)
        half = np.array([max(r1, r2), max(r1, r2), h / 2])
        self.box = (self.center - half, self.center + half)

    def surfaces(self, points):
        x, y, z = (points - self.center).T
        far = np.hypot(x, y)
        slant = (self.r2 - self.r1) / self.h
        zero, one = np.zeros_like(x), np.ones_like(x)
        value = np.stack([far - (self.r1 + self.r2) / 2 - slant * z,
                          z - self.h / 2, -z - self.h / 2])
        # On the axis any direction leads out
        across = np.where(far > 0, x / np.where(far > 0, far, 1), 1.0)
        along = np.where(far > 0, y / np.where(far > 0, far, 1), 0.0)
        gradient = np.stack([
            np.stack([across, along, -slant * one], axis=1),
            np.stack([zero, zero, one], axis=1),
            np.stack([zero, zero, -one], axis=1)])
        return value, gradient


class Sheet(Leaf):
    """What lies between two levels of a wavy function F.

    Args:
        F: function of three arrays of angles, x * scale[0] and so on.
        slope: its three derivatives; without, they come from differences.
        scale: angle per length along each axis.
        low, high: the levels.
    """
    n_surfaces = 2
    flat = (False, False)
    #: Step of the differences that give the slope of F, as an angle
    STEP = 1e-6

    def __init__(self, F, scale, low, high, slope=None):
        self.F, self.slope = F, slope
        self.scale = np.array(scale, dtype=float)
        self.low, self.high = float(low), float(high)
        self.least_slope = 0.3 * np.abs(self.scale).max()

    def surfaces(self, points):
        angles = [*(points * self.scale).T]
        value = self.F(*angles)
        if self.slope is not None:
            slope = np.stack(self.slope(*angles), axis=1)
        else:
            slope = np.stack([
                (self.F(*[a + self.STEP * (i == k)
                          for i, a in enumerate(angles)]) - value) / self.STEP
                for k in range(3)], axis=1)
        slope = slope * self.scale
        return (np.stack([value - self.high, self.low - value]),
                np.stack([slope, -slope]))


class Voxels(Leaf):
    """A model that has only its voxels: in or out, and roughly how far."""
    exact = False

    def __init__(self, model):
        self.model = model

    def _filled(self, index):
        shape = self.model._voxel_shape
        inside = np.all((index >= 0) & (index < shape), axis=1)
        i, j, k = np.where(inside[:, None], index, 0).T
        bit = i + shape[0] * (j + shape[1] * k)
        return inside & ((self.model.voxel_data[bit >> 3]
                          >> (7 - (bit & 7)).astype(np.uint8)) & 1).astype(bool)

    def surfaces(self, points):
        # How full the eight voxels around a point are
        self.model.render_volume()
        grid = self.model.grid
        size = grid.compute_size_vector() / grid.res_vector
        start = np.array([grid.xlim[0], grid.ylim[0], grid.zlim[0]])
        place = (points - start) / size - 0.5
        first = np.floor(place).astype(np.int64)
        part = place - first
        full = np.zeros(len(points))
        for corner in np.ndindex(2, 2, 2):
            share = np.prod(np.where(corner, part, 1 - part), axis=1)
            full += share * self._filled(first + corner)
        value = (1 - 2 * full) * size.max()
        return value[None], np.zeros((1, len(points), 3))


def _postfix(shape):
    """The leaves and operations of a shape, operands first.  A loop, since a
    union of a thousand parts is a thousand levels deep."""
    todo, items = [shape], []
    while todo:
        item = todo.pop()
        if isinstance(item, tuple):
            items.append(item[0])
            todo += [item[1], item[2]]
        else:
            items.append(item)
    return items[::-1]


# Of two values, whether the first one counts, and the sign of the second
_CHOICE = {'or': (np.less_equal, 1), 'and': (np.greater_equal, 1),
           'sub': (np.greater_equal, -1)}


def _pick(op, left, right):
    """Value and surface of a boolean, from those of its sides."""
    if op == 'xor':         # in one, and not in both
        either, both = _pick('or', left, right), _pick('and', left, right)
        return _pick('sub', either, both)
    better, sign = _CHOICE[op]
    first = better(left[0], sign * right[0])
    return (np.where(first, left[0], sign * right[0]),
            np.where(first, left[1], right[1]))


def _of_leaf(model):
    """The functions of a part that is no boolean, or a stand-in."""
    source = getattr(model, 'source', None)
    if model.voxel_data is not None and model.voxel_data is not model._rendered:
        return Voxels(model)        # somebody put other voxels in
    if source is None:
        shape = model._formula() if _has_formula(type(model)) else None
        return Voxels(model) if shape is None else shape
    leaves = [item.placed(model.M4inv) if isinstance(item, Leaf) else item
              for item in _postfix(_of_leaf(source))]
    return _assembled(leaves)


def _has_formula(kind):
    """Whether a class has functions for what it renders.  One that renders
    something else than the class it comes from needs its own."""
    def depth(name):
        return next(i for i, k in enumerate(kind.__mro__) if name in vars(k))
    return depth('_formula') <= min(depth('_render_numpy'),
                                    depth('_render_cython'))


def _assembled(items):
    """The tree of a list from _postfix()."""
    done = []
    for item in items:
        if isinstance(item, str):
            right, left = done.pop(), done.pop()
            item = (item, left, right)
        done.append(item)
    return done[0]


def shape_of(model):
    """The shape of a part as a tree: a leaf, or (operation, tree, tree)."""
    if not model._is_tree:
        return _of_leaf(model)
    plan = model._plan_execution()
    results = [_of_leaf(leaf.model) for leaf in plan.leaves]
    n = len(results)
    for op, left, right in plan.operations:     # -1 is the first result
        results.append((op, *(results[ref if ref >= 0 else n - ref - 1]
                              for ref in (left, right))))
    return results[-1]


def has_exact(shape):
    """Whether any part of a shape has functions."""
    return any(isinstance(item, Leaf) and item.exact
               for item in _postfix(shape))


class Shape:
    """A tree of leaves; its surfaces are numbered through all of them."""

    def __init__(self, tree):
        self.items = _postfix(tree)
        self.leaves = [x for x in self.items if isinstance(x, Leaf)]
        counts = [leaf.n_surfaces for leaf in self.leaves]
        self.first = np.cumsum([0] + counts)
        self.leaf_of = np.repeat(np.arange(len(self.leaves)), counts)
        #: For each surface, whether points can be moved onto it
        self.exact = np.repeat([leaf.exact for leaf in self.leaves], counts)
        self.flat = np.concatenate([leaf.flat for leaf in self.leaves])
        #: Which way each surface faces in the part: 1 as its function rises, -1
        #: against it, 0 where that depends on the place
        self.sides = np.repeat(self._sides(), counts)
        boxes = [leaf.world_box() for leaf in self.leaves]
        none = np.full(3, np.inf)
        self._low = np.array([-none if b is None else b[0] for b in boxes])
        self._high = np.array([none if b is None else b[1] for b in boxes])

    def _sides(self):
        """1 for a leaf that is filled, -1 for one that is cut away, and 0
        inside an exclusive or, where it can be either."""
        side, sides = [1], []               # from the last operation back
        for item in reversed(self.items):
            own = side.pop()
            if isinstance(item, Leaf):
                sides.append(own)
            else:
                left, right = {'sub': (1, -1), 'xor': (0, 0)}.get(item, (1, 1))
                side += [own * left, own * right]
        return np.array(sides[::-1], dtype=int)

    def _near(self, points, margin):
        """The tree as it is around these points: a leaf that ends elsewhere is
        empty there, and takes with it what it was cut with."""
        near = ((self._low - margin <= points.max(axis=0))
                & (self._high + margin >= points.min(axis=0))).all(axis=1)
        items, number, done = [], 0, []     # done: program of each operand
        for item in self.items:
            if isinstance(item, Leaf):
                done.append([number] if near[number] else [])
                number += 1
                continue
            right, left = done.pop(), done.pop()
            if left and right:
                left.extend(right)
                left.append(item)
            elif item == 'and' or (item == 'sub' and not left):
                left = []
            else:
                left = left or right
            done.append(left)
        return done[0]

    def nearest(self, points, margin, how_many=0):
        """Value of the part at points, positive outside, and the surface that
        gives it.  With `how_many`, also the numbers (n, how_many) of the
        surfaces nearest to each point, -1 where there are fewer within the
        margin."""
        value = np.full(len(points), np.inf)
        surface = np.full(len(points), -1)
        close = np.full((len(points), how_many), -1)
        for start in range(0, len(points), CHUNK):
            part = slice(start, start + CHUNK)
            self._nearest(points[part], margin, value[part], surface[part],
                          close[part])
        return (value, surface, close) if how_many else (value, surface)

    def _nearest(self, points, margin, value, surface, close):
        program = self._near(points, margin)
        if not program:
            return
        at, done, values, numbers = np.arange(len(points)), [], [], []
        for item in program:
            if isinstance(item, str):
                right, left = done.pop(), done.pop()
                done.append(_pick(item, left, right))
                continue
            own = self.leaves[item].at(points)[0]
            most = own.argmax(axis=0)
            done.append((own[most, at], most + self.first[item]))
            if close.shape[1] and self.leaves[item].exact:
                values.append(own)
                numbers += range(self.first[item], self.first[item + 1])
        value[:], surface[:] = done[0]
        if values:
            far = np.abs(np.concatenate(values)).T
            best = np.argsort(far, axis=1, kind='stable')[:, :close.shape[1]]
            found = np.array(numbers)[best]
            found[np.take_along_axis(far, best, axis=1) > margin] = -1
            close[:, :found.shape[1]] = found

    def on(self, points, surface):
        """Value and gradient of one given surface for each point."""
        value, gradient = np.zeros(len(points)), np.zeros((len(points), 3))
        if len(points) == 0:
            return value, gradient
        leaf = self.leaf_of[surface]
        order = np.argsort(leaf, kind='stable')
        ends = np.flatnonzero(np.diff(leaf[order], append=-1)) + 1
        for start, end in zip(np.concatenate([[0], ends[:-1]]), ends):
            for low in range(start, end, CHUNK):
                some = order[low:min(low + CHUNK, end)]
                number = leaf[some[0]]
                v, g = self.leaves[number].at(points[some])
                pick = surface[some] - self.first[number], np.arange(len(some))
                value[some], gradient[some] = v[pick], g[pick]
        return value, gradient
