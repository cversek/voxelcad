"""Move a finished mesh onto the exact shape of the part, for `exact=True`.

A mesh made from voxels has round edges and faces that are a little uneven.
Where the part is made of shapes with functions, see shape_tree, its points can
be moved onto the true surfaces, in four steps:

1. Each point goes to the nearest surface of the part.  The tree of booleans
   tells whether a surface ends the part there.
2. An edge of the mesh between two surfaces is cut where these meet, and a
   triangle between three of them gets a point in their corner.  Cutting an edge
   changes both triangles on it alike, so a closed mesh stays closed.
3. Where triangles lie folded, their points slide along the surfaces or edges
   they are on.
   Where that does not help, a point of the mesh is put onto the edge or corner
   that gave trouble, and the cuts around it are made again.
4. What still is folded, or crosses another triangle, or has two points in one
   place, goes back to where the mesh was.  This is repeated until nothing is
   left to complain about.  It ends, for with every point back the mesh is the
   one from the voxels, with some of its triangles cut into smaller ones.

So the result is closed because no step can open it, and free of folds and
crossings because it was looked at.
"""
import copy

import numpy as np

from voxelcad.mesh_cross import crossings
from voxelcad.shape_tree import Shape

#: How far a point may move, in diagonals of a cell of samples.  The mesh runs
#: between samples inside and outside, so its place in a cell can be wrong by
#: the size of the cell, and that is its diagonal.  Sharp corners need most of
#: it: a cube's is up to 0.9 diagonals off, where half the points move by 0.1.
REACH = 1.0
#: A point this near to another surface, in samples, is moved onto both: a cut
#: beside it would leave a sliver
SNAP = 0.05
#: Rounds of cutting: a narrow face between two others needs a second one
CUTS = 3
#: Slides without a gain before the rest is left as it is
SLIDES = 4
#: How often points are put elsewhere and the cuts around them made again
TRIES = 10
#: Bad triangles from which on a try must mend a tenth, or it was the last
HOPELESS = 100
#: Triangles steeper than this against their surface count as folded (cosine)
FOLDED = 0.05
#: Neighbors that turn by more than this lie on each other (cosine)
BENT = -0.9
#: Points nearer than this to each other, in samples, are in one place
APART = 1e-4


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _unit(vectors):
    size = np.sqrt(_dot(vectors, vectors))[..., None]
    return vectors / np.maximum(size, 1e-300)


def _face_normals(points, faces):
    a, b, c = (points[faces[:, k]] for k in range(3))
    return np.cross(b - a, c - a)


def _sum_at(where, vectors, n):
    """Sum of the vectors that go to each of n places."""
    return np.stack([np.bincount(where, vectors[:, k], minlength=n)
                     for k in range(3)], axis=1)


def _edges(faces):
    """The edges (e, 2) of triangles, and the numbers (n, 3) of the edges of
    each: from corner 0 to 1, 1 to 2, 2 to 0."""
    ends = np.sort(np.stack([faces, np.roll(faces, -1, axis=1)], axis=2),
                   axis=2).reshape(-1, 2)
    n = int(faces.max()) + 1
    key, which = np.unique(ends[:, 0] * n + ends[:, 1], return_inverse=True)
    return np.stack([key // n, key % n], axis=1), which.reshape(-1, 3)


def _cut(faces, middle, center, points):
    """Triangles, and which one each is a piece of, once edges have a point.

    Args:
        middle: number of the new point on each edge of a triangle, or -1.
        center: number of a new point inside it, or -1.
        points: where all of them will be; a quad is cut the shorter way.
    """
    pieces, parent = [], []

    def add(who, *corners):
        pieces.append(np.stack(corners, axis=1))
        parent.append(who)

    count = (middle >= 0).sum(axis=1) + 4 * (center >= 0)
    add(np.flatnonzero(count == 0), *faces[count == 0].T)
    for turn in range(3):
        f, m = np.roll(faces, -turn, axis=1), np.roll(middle, -turn, axis=1)
        t = np.flatnonzero((count == 1) & (m[:, 0] >= 0))
        add(t, f[t, 0], m[t, 0], f[t, 2])
        add(t, m[t, 0], f[t, 1], f[t, 2])
        t = np.flatnonzero((count == 2) & (m[:, 2] < 0))
        (a, b, c), (p, q, _) = f[t].T, m[t].T
        add(t, p, b, q)
        across = (np.linalg.norm(points[a] - points[q], axis=1)
                  < np.linalg.norm(points[p] - points[c], axis=1))
        add(t, a, p, np.where(across, q, c))
        add(t, np.where(across, a, p), q, c)
        # Around a center: each side, in two halves if it was cut
        t = np.flatnonzero(center >= 0)
        half = m[t, 0] >= 0
        add(t, f[t, 0], np.where(half, m[t, 0], f[t, 1]), center[t])
        t = t[half]
        add(t, m[t, 0], f[t, 1], center[t])
    return np.concatenate(pieces), np.concatenate(parent)


class _Surfaces:
    """Finds places on the surfaces of a part, near given points."""

    def __init__(self, shape, spacing):
        self.shape = shape
        self.reach = REACH * float(np.linalg.norm(spacing))
        self.cell = float(np.max(spacing))
        self.step = step = float(np.min(spacing))
        self.exactly = 1e-6 * step      # on a surface
        self.beside = 1e-3 * step       # a look to either side of it

    def value(self, points):
        return self.shape.nearest(points, 2 * self.reach)[0]

    def _on(self, points, surfaces):
        n, m = surfaces.shape
        value, slope = self.shape.on(np.repeat(points, m, axis=0),
                                     surfaces.ravel())
        return value.reshape(n, m), slope.reshape(n, m, 3)

    def meet(self, points, surfaces):
        """Points moved the shortest way onto all of their surfaces (n, m).

        Returns them, the slopes of the surfaces there (n, m, 3), and whether
        they arrived: surfaces that run side by side don't meet."""
        points, slopes = points.copy(), np.zeros(surfaces.shape + (3,))
        todo = np.arange(len(points))
        for _ in range(8):              # Newton, with steps of limited size
            off, slope = self._on(points[todo], surfaces[todo])
            slopes[todo] = slope
            far = np.abs(off).max(axis=1) > 0.01 * self.exactly
            todo, off, slope = todo[far], off[far], slope[far]
            if len(todo) == 0:
                break
            square = (slope @ slope.transpose(0, 2, 1)
                      + 1e-9 * np.eye(surfaces.shape[1]))
            pull = np.linalg.solve(square, off[..., None])[..., 0]
            move = np.einsum('nmi,nm->ni', slope, pull)
            size = np.sqrt(_dot(move, move))
            points[todo] -= move * np.minimum(
                1, self.step / np.maximum(size, 1e-300))[:, None]
        arrived = np.ones(len(points), dtype=bool)
        arrived[todo] = False
        return points, slopes, arrived

    def _ends_part(self, points, slopes):
        """Whether the part ends at points on some of its surfaces: around them
        not all is filled, nor all empty.  Two solids that share a face have a
        surface there, but the part goes on.  Also which way is out along the
        first slope: 1 or -1."""
        ends = np.abs(self.value(points)) < self.exactly
        t = np.flatnonzero(ends)
        signs = 2.0 * np.array(list(np.ndindex(*(2,) * slopes.shape[1]))) - 1
        ways = _unit(np.einsum('sm,nmi->sni', signs, slopes[t]))
        filled = self.value((points[t] + self.beside * ways).reshape(-1, 3)
                            ).reshape(len(signs), -1) < 0
        ends[t] = filled.any(axis=0) & ~filled.all(axis=0)
        out = np.ones(len(points))
        out[t] = np.where(filled[-1], -1.0, 1.0)
        return ends, out

    def try_on(self, points, surfaces, base, normal=None):
        """Move points onto given surfaces.

        Returns them, and whether they are good: on the part, within reach of
        `base`, and facing the way of `normal`, which the far side of a thin
        wall does not."""
        moved, slopes, good = self.meet(points, surfaces)
        good &= np.linalg.norm(moved - base, axis=1) < self.reach
        t = np.flatnonzero(good)
        ends, out = self._ends_part(moved[t], slopes[t])
        if normal is not None and surfaces.shape[1] == 1:
            ends &= _dot(slopes[t, 0], normal[t]) * out > FOLDED
        good[t] = ends
        return moved, good

    def nearest_of(self, points, choices, base, normal=None):
        """The nearest good place among several choices of surfaces.

        `choices` is (n, c, m), -1 for none.  Returns the places, their
        surfaces (n, 3) and whether there was one."""
        n, c, m = choices.shape
        who, which = np.nonzero((choices >= 0).all(axis=2))
        tried = choices[who, which]
        moved, good = self.try_on(points[who], tried, base[who],
                                  None if normal is None else normal[who])
        far = np.full((n, c), np.inf)
        far[who, which] = np.where(
            good, np.linalg.norm(moved - points[who], axis=1), np.inf)
        best = far.argmin(axis=1)
        chosen = np.flatnonzero(good & (which == best[who]))
        place, labels = points.copy(), np.full((n, 3), -1)
        place[who[chosen]] = moved[chosen]
        labels[who[chosen], :m] = tried[chosen]
        return place, labels, np.isfinite(far.min(axis=1))

    #: Which of the surfaces near a point are tried, one, two and three at once
    _SETS = ([(i,) for i in range(6)],
             [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)],
             [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)])

    def nearest(self, points, normal, base):
        """The nearest place on the part for each point, and its surfaces
        (n, 3), -1 for none.  Without any, a point stays."""
        place, labels = points.copy(), np.full((len(points), 3), -1)
        _, first = self.shape.nearest(points, 2 * self.reach)
        t = np.flatnonzero((first >= 0) & self.shape.exact[first])
        moved, good = self.try_on(points[t], first[t, None], base[t], normal[t])
        place[t[good]], labels[t[good], 0] = moved[good], first[t[good]]
        # Beside an edge the nearest surface may end before the point gets there
        t = t[~good]
        near = self.shape.nearest(points[t], self.reach, 6)[2]
        for sets in self._SETS:
            moved, found, good = self.nearest_of(
                points[t], near[:, np.array(sets)], base[t], normal[t])
            place[t[good]], labels[t[good]] = moved[good], found[good]
            t, near = t[~good], near[~good]
        return place, labels


class _Net:
    """The mesh on its way: `base` is where a point was on the mesh from the
    voxels, `place` where it is now, and `labels` the surfaces it lies on."""

    def __init__(self, surfaces, points, faces):
        self.surfaces = surfaces
        self.base = np.asarray(points, dtype=float)
        self.faces = np.asarray(faces, dtype=np.int64)
        self._listed = self._others = None
        #: Points that must stay, for others hold on to them
        self.held = np.zeros(len(self.base), dtype=bool)
        #: Normal each triangle had, or the one it is a piece of
        self.was = _face_normals(self.base, self.faces)
        self.origin = np.arange(len(self.faces))
        #: Triangles with nothing to cut or to slide around them
        self.calm = np.ones(len(self.faces), dtype=bool)
        self.normal = _unit(sum(_sum_at(self.faces[:, k], self.was,
                                        len(self.base)) for k in range(3)))
        self.place, self.labels = surfaces.nearest(self.base, self.normal,
                                                   self.base)

    def edges_now(self):
        """_edges() of the triangles as they are, worked out once."""
        if self._listed is None or self._listed[0] is not self.faces:
            self._listed = (self.faces, *_edges(self.faces))
        return self._listed[1:]

    def in_common(self, groups):
        """A surface that all points of each group (n, m) lie on, or -1.  By its
        number or, for two surfaces in one place, by its value."""
        found = np.full(len(groups), -1)
        for c in range(groups.shape[1]):
            for i in range(3):
                t = np.flatnonzero(found < 0)
                label = self.labels[groups[t, c], i]
                t, label = t[label >= 0], label[label >= 0]
                on = np.ones(len(t), dtype=bool)
                for d in range(groups.shape[1]):
                    known = (self.labels[groups[t, d]]
                             == label[:, None]).any(axis=1)
                    look = np.flatnonzero(on & ~known)
                    value, _ = self.surfaces.shape.on(
                        self.place[groups[t[look], d]], label[look])
                    on[look] = np.abs(value) < 2 * self.surfaces.exactly
                found[t[on]] = label[on]
        return found

    def _add(self, ends, sets):
        """New points amid the points `ends` (n, m), where the surfaces of these
        meet, else on the nearest one.  Returns their numbers."""
        start, base = self.place[ends].mean(axis=1), self.base[ends].mean(axis=1)
        normal = _unit(self.normal[ends].sum(axis=1))
        choices = np.stack([np.stack(
            [self.labels[ends[:, k], i] for k, i in enumerate(which)], axis=1)
            for which in sets], axis=1)
        order = np.sort(choices, axis=2)
        choices[(np.diff(order, axis=2) == 0).any(axis=2)] = -1
        place, labels, good = self.surfaces.nearest_of(start, choices, base)
        t = np.flatnonzero(~good)
        place[t], labels[t] = self.surfaces.nearest(start[t], normal[t],
                                                    base[t])
        lost = labels[:, 0] < 0
        place[lost] = base[lost]
        numbers = len(self.base) + np.arange(len(ends))
        self.base = np.vstack([self.base, base])
        self.place = np.vstack([self.place, place])
        self.labels = np.vstack([self.labels, labels])
        self.normal = np.vstack([self.normal, normal])
        self.held = np.append(self.held, np.zeros(len(ends), dtype=bool))
        return numbers

    def _apart(self, edges):
        """Edges whose ends lie on surfaces, but on none together."""
        both = np.flatnonzero((self.labels[edges, 0] >= 0).all(axis=1)
                              & (self.labels[edges[:, 0]]
                                 != self.labels[edges[:, 1]]).any(axis=1))
        return both[self.in_common(edges[both]) < 0]

    def snap(self):
        """Move points that are nearly on the edge between two surfaces there."""
        edges, _ = self.edges_now()
        t = self._apart(edges)
        a, b = np.vstack([edges[t], edges[t, ::-1]]).T
        pair = np.stack([self.labels[a, 0], self.labels[b, 0]], axis=1)
        off, _ = self.surfaces.shape.on(self.place[a], pair[:, 1])
        near = np.flatnonzero((np.abs(off) < SNAP * self.surfaces.step)
                              & (self.labels[a, 1] < 0))
        _, once = np.unique(a[near], return_index=True)
        a, pair = a[near[once]], pair[near[once]]
        place, good = self.surfaces.try_on(self.place[a], pair, self.base[a])
        a, pair, place = a[good], pair[good], place[good]
        # A triangle with all its corners on one edge would have no width
        second = np.full(len(self.base), -1)
        second[a] = np.arange(len(a))
        flat = (second[self.faces] >= 0).all(axis=1)
        good = ~np.isin(a, self.faces[flat, 0])
        self.place[a[good]] = place[good]
        self.labels[a[good], :2] = pair[good]

    def cut(self):
        """Cut every edge between two surfaces, and every triangle between
        three.  False if there was none."""
        edges, of = self.edges_now()
        t = self._apart(edges)
        middle = np.full(len(edges), -1)
        middle[t] = self._add(edges[t], list(np.ndindex(2, 2)))
        middle = middle[of]
        # Three edges cut, or each corner on two surfaces and no one on all
        corner = (middle >= 0).all(axis=1)
        rest = np.flatnonzero((middle < 0).all(axis=1) & (
            (self.labels[self.faces, 1] >= 0).sum(axis=1) >= 2))
        corner[rest] = ((self.labels[self.faces[rest], 0] >= 0).all(axis=1)
                        & (self.in_common(self.faces[rest]) < 0))
        inside = np.flatnonzero(corner)
        center = np.full(len(self.faces), -1)
        center[inside] = self._add(self.faces[inside],
                                   list(np.ndindex(2, 2, 2)))
        if len(t) == 0 and len(inside) == 0:
            return False
        self.faces, parent = _cut(self.faces, middle, center, self.place)
        self.was = self.was[parent]
        self.origin, self.calm = self.origin[parent], self.calm[parent]
        return True

    def settle(self):
        """Note the surface of each triangle, once all are cut."""
        self.surface = self.in_common(self.faces)
        self.back = np.zeros(len(self.base), dtype=bool)

    def _beside(self, t):
        """The triangle across each edge of the triangles t, or itself where
        there is none, or more than one."""
        edges, of = self.edges_now()
        if self._others is None or self._others[0] is not self.faces:
            order = np.argsort(of, axis=None, kind='stable')
            first = np.cumsum(np.bincount(of.ravel(), minlength=len(edges)))
            two = np.flatnonzero(np.diff(first, prepend=0) == 2)
            a, b = order[first[two] - 2], order[first[two] - 1]
            other = np.repeat(np.arange(len(self.faces)), 3)
            other[a], other[b] = b // 3, a // 3
            self._others = (self.faces, other.reshape(-1, 3))
        return self._others[1][t]

    def _wrong_way(self, t, normal):
        """Triangles on one surface that don't face as it does."""
        surface, shape = self.surface[t], self.surfaces.shape
        _, slope = shape.on(self.place[self.faces[t]].mean(axis=1), surface)
        side = shape.sides[surface].astype(float)
        # Inside an exclusive or a surface faces either way
        either = side == 0
        side[either] = np.sign(_dot(slope[either], self.was[t[either]]))
        return _dot(normal, slope) * side <= FOLDED

    def folded(self, t):
        """Which of the triangles t lie folded: turned against the surface they
        are on, or, for those on several or none, back onto a neighbor."""
        points = self.place.astype(np.float32).astype(float)
        back = self.back[self.faces[t]]
        t, back = t[~back.all(axis=1)], back[~back.all(axis=1)]
        normal = _unit(_face_normals(points, self.faces[t]))
        on_one = (self.surface[t] >= 0) & ~back.any(axis=1)
        bad = (normal == 0).all(axis=1)
        bad[on_one] |= self._wrong_way(t[on_one], normal[on_one])
        # Inside an exclusive or the surface does not tell which way is right
        k = np.flatnonzero(~on_one | (
            self.surfaces.shape.sides[self.surface[t]] == 0))
        beside = _face_normals(points, self.faces[self._beside(t[k]).ravel()])
        turn = _dot(_unit(beside).reshape(-1, 3, 3), normal[k, None])
        bad[k] |= (turn < BENT).any(axis=1) | (
            _dot(normal[k], _unit(self.was[t[k]])) < -0.5)
        return t[bad]

    def _around(self, points):
        """Triangles that have one of these points."""
        some = np.zeros(len(self.base), dtype=bool)
        some[points] = True
        return np.flatnonzero(some[self.faces].any(axis=1))

    def slide(self, bad):
        """Move the points around bad triangles amid their neighbors, along
        their surface or edge.  Returns those that moved."""
        some = np.zeros(len(self.base), dtype=bool)
        some[self.faces[bad]] = True
        edges, _ = self.edges_now()
        some[edges[some[edges].any(axis=1)]] = True
        some &= ~self.held & (self.labels[:, 0] >= 0) & (self.labels[:, 2] < 0)
        a, b = np.vstack([edges, edges[:, ::-1]]).T
        a, b = a[some[a]], b[some[a]]
        # A point on an edge has only the neighbors on that edge
        for i in (0, 1):
            t = np.flatnonzero(self.labels[a, 1] >= 0)
            off, _ = self.surfaces.shape.on(self.place[b[t]], self.labels[a[t], i])
            stay = np.ones(len(a), dtype=bool)
            stay[t] = np.abs(off) < 2 * self.surfaces.exactly
            a, b = a[stay], b[stay]
        count = np.bincount(a, minlength=len(self.base))
        moved = np.flatnonzero(count >= 2)
        amid = _sum_at(a, self.place[b], len(self.base))[moved]
        amid = (amid / count[moved, None] + self.place[moved]) / 2
        done = [np.empty(0, dtype=np.int64)]
        for m in (1, 2):
            t = np.flatnonzero((self.labels[moved] >= 0).sum(axis=1) == m)
            place, good = self.surfaces.try_on(
                amid[t], self.labels[moved[t], :m], self.base[moved[t]],
                self.normal[moved[t]])
            done.append(moved[t[good]])
            self.place[done[-1]] = place[good]
        return np.concatenate(done)

    def finish(self):
        """Cut, slide, and return the triangles that are still bad."""
        for _ in range(CUTS):
            if not self.cut():
                break
        self.settle()
        bad = self.unfold()
        if len(bad) and self._flip(bad):
            bad = self.unfold()
        same = self._around(self._in_one_place())
        return np.union1d(np.union1d(bad, same), self.crossed())

    def copy(self):
        """This net, to try things on."""
        net = copy.copy(self)
        # All else is replaced when it changes, and not written to
        net.place, net.labels = self.place.copy(), self.labels.copy()
        return net

    def part(self, points, rings=3):
        """The triangles around some points, as a net of its own.  Its border
        is held, so that take() can put it back.  Also which they are."""
        some = np.zeros(len(self.base), dtype=bool)
        some[points] = True
        for _ in range(rings):
            some[self.faces[some[self.faces].any(axis=1)]] = True
        inside = some[self.faces].all(axis=1)
        net = self.copy()
        net.points, faces = np.unique(self.faces[inside], return_inverse=True)
        net.faces = faces.reshape(-1, 3)
        net.was, net.origin = self.was[inside], np.arange(len(net.faces))
        net.calm = np.zeros(len(net.faces), dtype=bool)
        border = self.held.copy()
        border[self.faces[~inside]] = True
        net.held = border[net.points]
        for name in ('base', 'place', 'labels', 'normal'):
            setattr(net, name, getattr(self, name)[net.points])
        return net, inside

    def take(self, net, inside):
        """Put a part back that was cut.  Returns the numbers its triangles
        have here."""
        old, n = len(net.points), len(self.base)
        number = np.append(net.points, n + np.arange(len(net.base) - old))
        for name in ('base', 'place', 'labels', 'normal', 'held', 'back'):
            new = getattr(net, name)
            whole = np.concatenate([getattr(self, name), new[old:]])
            if name != 'held':
                whole[net.points] = new[:old]
            setattr(self, name, whole)
        self.faces = np.vstack([self.faces[~inside], number[net.faces]])
        for name in ('was', 'surface', 'calm'):
            setattr(self, name, np.concatenate([getattr(self, name)[~inside],
                                                getattr(net, name)]))
        return len(self.faces) - len(net.faces) + np.arange(len(net.faces))

    def busy(self):
        """Points with something to do around them: an edge to cut, or a
        triangle that lies folded already."""
        edges, _ = self.edges_now()
        self.settle()
        bad = self.folded(np.arange(len(self.faces)))
        return np.concatenate([
            edges[self._apart(edges)].ravel(), self.faces[bad].ravel(),
            np.flatnonzero(self.labels[:, 1] >= 0), self._in_one_place()])

    def finished(self):
        """A copy that is cut and slid, after points of this net were pinned
        where that helped; and its triangles that are still bad."""
        net = self.copy()
        bad = net.finish()
        if len(bad) and self._repair(net, bad):
            again = self.copy()
            still = again.finish()
            if len(still) < len(bad):
                return again, still
        return net, bad

    def _repair(self, trial, bad):
        """Put points of this net, not cut yet, onto the edges and corners that
        gave trouble when a copy of it was cut: a cut then ends at them, and
        does not pass by.  Only the surroundings are tried again.  False if
        nothing got better."""
        trouble_at = self.faces[trial.origin[bad]].ravel()
        free = ~self.held           # each point is tried once
        better, tries, fewest = False, 0, np.inf
        while tries < TRIES and len(trouble_at):
            part, _ = self.part(trouble_at)
            trial, bad, before = part._try_out()
            # Where much is bad and hardly less than before, the part is too
            # fine for its samples, and more tries only take time
            if len(bad) == 0 or len(bad) > max(HOPELESS, 0.9 * fewest):
                break
            fewest = len(bad)
            place, labels = part.place.copy(), part.labels.copy()
            pinned = part._pin(trial, bad, free[part.points] & ~part.held)
            if len(pinned) == 0:
                break
            free[part.points[pinned]] = False
            while len(pinned):
                trial, bad, now = part._try_out()
                tries += 1
                worse = pinned[now[pinned] >= before[pinned]]
                if tries >= TRIES:
                    worse = pinned
                if len(worse) == 0:
                    break
                part.place[worse], part.labels[worse] = place[worse], labels[worse]
                pinned = np.setdiff1d(pinned, worse)
            better |= len(pinned) > 0
            if len(pinned) == 0 and len(bad) > HOPELESS:
                break
            self.place[part.points] = part.place
            self.labels[part.points] = part.labels
            trouble_at = part.points[part.faces[trial.origin[bad]]].ravel()
        return better

    def _try_out(self):
        """Finish a copy.  Returns it, its bad triangles, and for each point the
        most of them around it or a neighbor."""
        trial = self.copy()
        bad = trial.finish()
        per_face = np.bincount(trial.origin[bad], minlength=len(self.faces))
        around = sum(np.bincount(self.faces[:, k], per_face,
                                 minlength=len(self.base)) for k in range(3))
        trouble = np.zeros(len(self.base))
        for k in range(3):
            np.maximum.at(trouble, self.faces[:, k],
                          around[self.faces].max(axis=1))
        return trial, bad, trouble

    def _pin(self, trial, bad, free):
        """Move the nearest free corner of each bad triangle to where the
        surfaces in it meet.  Returns the points moved."""
        origin = np.unique(trial.origin[bad])
        piece = np.isin(trial.origin, origin)
        row = np.searchsorted(origin, trial.origin[piece])
        labels = trial.labels[trial.faces[piece]].reshape(len(row), -1)
        pairs = np.stack([np.repeat(row, labels.shape[1]), labels.ravel()], 1)
        pairs = np.unique(pairs[pairs[:, 1] >= 0], axis=0)
        # Four of them for each triangle, -1 where there are fewer
        nth = np.arange(len(pairs)) - np.searchsorted(pairs[:, 0], pairs[:, 0])
        found = np.full((len(origin), 4), -1)
        found[pairs[nth < 4, 0], nth[nth < 4]] = pairs[nth < 4, 1]
        for sets in ([(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)],
                     [(0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)]):
            m = len(sets[0])
            choices = found[:, np.array(sets)]
            fine = free[self.faces[origin]] & (
                (self.labels[self.faces[origin]] >= 0).sum(axis=2) < m)
            tri, which, c = np.nonzero((choices >= 0).all(axis=2)[:, :, None]
                                       & fine[:, None])
            who, sets = self.faces[origin[tri], c], choices[tri, which]
            place, good = self.surfaces.try_on(self.place[who], sets,
                                               self.base[who])
            who, sets, place, tri = who[good], sets[good], place[good], tri[good]
            if len(who) == 0:
                continue
            # One point for each corner of the part, or each bad triangle: the
            # one that most of the triangles there share, then the nearest
            if m == 3:
                taken = self.place[self.labels[:, 2] >= 0]
                spot = np.vstack([taken, place]) / (0.01 * self.surfaces.step)
                _, spot = np.unique(np.rint(spot), axis=0, return_inverse=True)
                spot = spot.reshape(-1)
                fresh = ~np.isin(spot[len(taken):], spot[:len(taken)])
                spot = spot[len(taken):][fresh]
                who, sets, place = who[fresh], sets[fresh], place[fresh]
            else:
                spot = tri
            far = np.linalg.norm(place - self.place[who], axis=1)
            _, same, votes = np.unique(spot * len(self.base) + who,
                                       return_inverse=True, return_counts=True)
            order = np.lexsort([far, -votes[same.reshape(-1)], spot])
            k = order[np.unique(spot[order], return_index=True)[1]]
            who, once = np.unique(who[k], return_index=True)
            k = k[once]
            self.place[who], self.labels[who] = place[k], -1
            self.labels[who, :m] = sets[k]
            if len(who):            # corners first, and edges in another go
                return who
        return np.empty(0, dtype=np.int64)

    def unfold(self):
        """Slide points until no triangle is folded, or for a while.  Returns
        those that still are."""
        bad = self.folded(np.arange(len(self.faces)))
        fewest, waited = len(bad), 0
        for _ in range(3 * SLIDES):
            if len(bad) == 0 or waited == SLIDES:
                break
            near = self._around(self.slide(bad))
            bad = np.union1d(np.setdiff1d(bad, near), self.folded(near))
            waited = 0 if len(bad) < fewest else waited + 1
            fewest = min(fewest, len(bad))
        return bad

    def _flip(self, bad):
        """Get rid of triangles without width, whose corners lie on one edge of
        the part: the middle corner is joined to the point across, in place of
        the other two.  As closed as before.  False if there is none."""
        f = self.faces[bad]
        corner = self.place[f]
        side = np.linalg.norm(np.roll(corner, -1, axis=1) - corner, axis=2)
        longest = side.argmax(axis=1)
        width = np.linalg.norm(_face_normals(self.place, f), axis=1)
        width /= np.maximum(side.max(axis=1), 1e-300) ** 2
        k = np.arange(len(bad))
        other = self._beside(bad)[k, longest]
        a, c, b = (f[k, (longest + i) % 3] for i in range(3))
        across = self.faces[other].sum(axis=1) - a - c
        # Not where a neighbor changes too, or the two are neighbors already
        fine = (width < 0.01) & (other != bad) & ~np.isin(other, bad)
        fine &= np.bincount(other, minlength=len(self.faces))[other] == 1
        edges, _ = self.edges_now()
        n = len(self.base)
        new = np.minimum(b, across) * n + np.maximum(b, across)
        fine &= ~np.isin(new, edges[:, 0] * n + edges[:, 1])
        # Also with the points back, the two must not lie folded
        for tri in ((a, across, b), (across, c, b)):
            fine &= _dot(_face_normals(self.base, np.stack(tri, axis=1)),
                         self.was[other]) > 0
        k = np.flatnonzero(fine)
        _, once = np.unique(new[k], return_index=True)
        k = k[once]
        self.faces = self.faces.copy()
        self.faces[bad[k]] = np.stack([a, across, b], axis=1)[k]
        self.faces[other[k]] = np.stack([across, c, b], axis=1)[k]
        both = np.concatenate([bad[k], other[k]])
        for name in ('was', 'origin'):
            values = getattr(self, name).copy()
            values[bad[k]] = values[other[k]]
            setattr(self, name, values)
        self.surface[both] = self.in_common(self.faces[both])
        return len(k) > 0

    def _in_one_place(self):
        """Points that are in the same place as another."""
        points = self.place.astype(np.float32).astype(float)
        # Along a line that is square to no face of any likely part, few points
        # come after each other this closely
        along = points @ [0.5377, 0.7313, 0.4196]
        order, apart = np.argsort(along), APART * self.surfaces.step
        points, along, found = points[order], along[order], []
        at, step = np.arange(len(points)), 1
        while True:
            at = at[at + step < len(points)]
            at = at[along[at + step] - along[at] <= apart]
            if len(at) == 0:
                break
            off = np.abs(points[at + step] - points[at]).max(axis=1)
            found += [at[off <= apart], at[off <= apart] + step]
            step += 1
        return order[np.concatenate(found)] if found else at

    def crossed(self, changed=None):
        """Triangles that pass through another one."""
        points = self.place.astype(np.float32).astype(float)
        # Triangles in one plane don't cross, nor do those that have not moved.
        # On a curved surface they can where a wall was too thin for the mesh,
        # which is no calm place
        flat = self.surfaces.shape.flat[self.surface] | self.calm
        group = np.where(flat & ~self.back[self.faces].any(axis=1),
                         self.surface, -1)
        still = (self.place == self.base).all(axis=1)[self.faces].all(axis=1)
        group[still] = len(self.surfaces.shape.exact)
        return np.unique(crossings(points, self.faces, self.surfaces.cell,
                                   group, changed))

    def give_back(self, bad):
        """Return points to the mesh from the voxels until all is well."""
        bad = np.concatenate([bad, self.crossed(),
                              self.folded(np.arange(len(self.faces)))])
        changed = None
        while True:
            if changed is not None:
                bad = np.union1d(bad, self.crossed(changed))
            points = np.union1d(self.faces[bad], self._in_one_place())
            points = points[~self.back[points]]
            if len(points) == 0:
                break
            self.back[points] = True
            self.place[points] = self.base[points]
            near = self._around(points)
            changed = np.zeros(len(self.faces), dtype=bool)
            changed[near] = True
            bad = self.folded(near)


def onto_shape(points, faces, tree, spacing):
    """Move a closed mesh onto the exact shape it was made from.

    Args:
        points, faces: the mesh, (n, 3) and (m, 3).
        tree: the shape, see shape_tree.
        spacing: distances between the samples the mesh was made from, three.

    Returns:
        (points, faces): the new mesh, float32 and int64.
    """
    net = _moved(points, faces, tree, spacing)
    return net.place.astype(np.float32), net.faces


def _moved(points, faces, tree, spacing):
    net = _Net(_Surfaces(Shape(tree), spacing), points, faces)
    net.snap()
    # Most triangles are done now; the rest is a small mesh of its own
    part, inside = net.part(net.busy())
    bad = np.empty(0, dtype=np.int64)
    if inside.any():
        part, bad = part.finished()
        bad = net.take(part, inside)[bad]
    net.give_back(bad)
    return net
