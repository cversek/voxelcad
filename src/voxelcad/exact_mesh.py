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
   Where that does not help, the triangles of that plane around the place are
   taken out and the hole is filled anew, or two points are pulled into one.
   Both put a patch in the place of another with the same rim, which opens
   nothing.  And a point of the mesh is put onto the edge or corner that gave
   trouble, and the cuts around it are made again.
4. What still is folded, or crosses another triangle, or has two points in one
   place, goes back to where the mesh was.  This is repeated until nothing is
   left to complain about.  It ends, for with every point back the mesh is the
   one from the voxels, with some of its triangles cut into smaller ones.  Only
   where a patch was put in it need not be: if something is wrong there even
   then, all is done again without patches near that place.

So the result is closed because no step can open it, and free of folds and
crossings because it was looked at.
"""
import copy

import numpy as np

from voxelcad._vectors import dot, face_normals, unit
from voxelcad.mesh_cross import crossings
from voxelcad.shape_tree import Shape

#: How far a point may move, in diagonals of a cell of samples.  The mesh runs
#: between samples inside and outside, so its place can be wrong by the size of
#: a cell, and that is its diagonal: the corner of a cube is up to 0.9 off, where
#: half of all points move by 0.1.  Smoothing cuts off more of a sharper edge;
#: a point on an edge may go twice as far, which reaches those from 15 degrees.
REACH = 1.0
#: Rounds of cutting: a narrow face between two others needs a second one
CUTS = 3
#: Slides without a gain before the rest is left as it is
SLIDES = 4
#: How often points are put elsewhere and the cuts around them made again
TRIES = 5
#: Bad triangles from which on a try must mend a tenth, or it was the last
HOPELESS = 100
#: Triangles steeper than this against their surface count as folded (cosine)
FOLDED = 0.05
#: Neighbors that turn by more than this lie on each other (cosine)
BENT = -0.9
#: Surfaces that face the same way where they meet, to 2 degrees (cosine), have
#: no edge there
SMOOTH = 0.9994
#: Points that are merged where they lie folded are nearer than this, in samples
MERGE = 1.0
#: How often that is done in a row, and how often with new patches and slides
MERGES = 10
ROUNDS = 8
#: The most points around a patch that is filled anew
RIM = 30
#: Share of folded triangles from which on the shape is too fine for all that
DENSE = 0.25
#: How often all is done again without patches in more and more places
AGAIN = 6
#: Rounds of leaving the places as they were that can't be mended
LEFT = 3
#: Points nearer than this to each other, in samples, are in one place
APART = 1e-4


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


def _ears(points, taken):
    """Triangles, as positions in it, that fill a polygon (n, 2) which runs
    counterclockwise; None if it can't be, or only with an edge in `taken`."""
    size = float(np.ptp(points, axis=0).max()) ** 2
    left, triangles = np.arange(len(points)), []

    def turn(a, b, c):
        u, v = b - a, c - a
        return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]

    while len(left) > 2:
        before, after = np.roll(left, 1), np.roll(left, -1)
        a, b, c = points[before], points[left], points[after]
        area = turn(a, b, c)
        p = points[left][:, None]
        inside = np.minimum(np.minimum(turn(a, b, p), turn(b, c, p)),
                            turn(c, a, p)) >= -1e-9 * size
        # Its own corners are no obstacle
        for corner in (before, left, after):
            inside &= left[:, None] != corner
        free = (area > 1e-6 * size) & ~inside.any(axis=0)
        if len(left) > 3:
            free &= [(int(i), int(k)) not in taken
                     for i, k in zip(before, after)]
        # The one with the best shape: area against the squares of its sides
        shape = area / np.maximum(sum(((q - r) ** 2).sum(axis=1) for q, r in (
            (a, b), (b, c), (c, a))), 1e-300)
        ear = np.where(free, shape, 0).argmax()
        if not free[ear]:
            return None
        triangles.append((int(before[ear]), int(left[ear]), int(after[ear])))
        left = np.delete(left, ear)
    return triangles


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
            size = np.sqrt(dot(move, move))
            points[todo] -= move * np.minimum(
                1, self.step / np.maximum(size, 1e-300))[:, None]
        arrived = np.ones(len(points), dtype=bool)
        arrived[todo] = False
        return points, slopes, arrived

    def run_on(self, points, own, other):
        """Whether the surface each point is on goes over into another one
        near it without an edge, as the flat side of a slot into its end.  A
        cut there would sharpen nothing, and leave triangles without width."""
        pair = np.stack([own, other], axis=1)
        side = self.shape.sides[pair]
        smooth = (side != 0).all(axis=1)

        def facing(slopes, t):
            return dot(slopes[:, 0], slopes[:, 1]) * side[t].prod(axis=1)

        # First a quick look: near the place they face nearly one way
        t = np.flatnonzero(smooth)
        off, slopes = self._on(points[t], pair[t])
        near = (np.abs(off).max(axis=1) < 0.5 * self.cell) & (
            facing(slopes, t) > 0.8)
        smooth[t[~near]] = False
        if not near.any():
            return smooth
        t = t[near]
        place, slopes, _ = self.meet(points[t], pair[t])
        smooth[t] = (facing(slopes, t) > SMOOTH) & (
            np.linalg.norm(place - points[t], axis=1) < self.reach)
        return smooth

    def _ends_part(self, points, slopes):
        """Whether the part ends at points on some of its surfaces: around them
        not all is filled, nor all empty.  Two solids that share a face have a
        surface there, but the part goes on.  Also which way is out along the
        first slope: 1 or -1."""
        ends = np.abs(self.value(points)) < self.exactly
        t = np.flatnonzero(ends)
        signs = 2.0 * np.array(list(np.ndindex(*(2,) * slopes.shape[1]))) - 1
        ways = unit(np.einsum('sm,nmi->sni', signs, slopes[t]))
        filled = self.value((points[t] + self.beside * ways).reshape(-1, 3)
                            ).reshape(len(signs), -1) < 0
        # Each surface must matter: past a corner an edge runs on, and there one
        # of its two surfaces ends nothing any more
        m = slopes.shape[1]
        sides = filled.reshape((2,) * m + (len(t),))
        ends[t] = np.all([np.diff(sides, axis=k).any(axis=tuple(range(m)))
                          for k in range(m)], axis=0)
        out = np.ones(len(points))
        out[t] = np.where(filled[-1], -1.0, 1.0)
        return ends, out

    def try_on(self, points, surfaces, base, normal=None):
        """Move points onto given surfaces.

        Returns them, and whether they are good: on the part, within reach of
        `base`, and facing the way of `normal`, which the far side of a thin
        wall does not."""
        moved, slopes, good = self.meet(points, surfaces)
        good &= np.linalg.norm(moved - base, axis=1) < (
            self.reach * min(surfaces.shape[1], 2))
        # Two that lie in one place make no edge, nor a corner with a third
        for i, j in np.argwhere(np.triu(np.ones(2 * (slopes.shape[1],)), 1)):
            good &= np.abs(dot(slopes[:, i], slopes[:, j])) < SMOOTH
        t = np.flatnonzero(good)
        ends, out = self._ends_part(moved[t], slopes[t])
        if normal is not None and surfaces.shape[1] == 1:
            ends &= dot(slopes[t, 0], normal[t]) * out > FOLDED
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
        self.was = face_normals(self.base, self.faces)
        self.origin = np.arange(len(self.faces))
        #: Triangles with nothing to cut or to slide around them
        self.calm = np.ones(len(self.faces), dtype=bool)
        #: Those that _merge() and _refill() made
        self.joined = np.zeros(len(self.faces), dtype=bool)
        #: Places where triangles are cut, but not joined
        self.keep, self.joining = np.empty((0, 3)), True
        self.normal = unit(sum(_sum_at(self.faces[:, k], self.was,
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
        number, for two surfaces in one place by its value, and where one
        surface runs on into another it is either."""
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
                    if len(look) == 0:
                        continue
                    who = groups[t[look], d]
                    value, _ = self.surfaces.shape.on(self.place[who],
                                                      label[look])
                    on[look] = np.abs(value) < 2 * self.surfaces.exactly
                    look, who = look[~on[look]], who[~on[look]]
                    for own in self.labels[who].T:
                        k = np.flatnonzero(own >= 0)
                        if len(k):
                            on[look[k]] |= self.surfaces.run_on(
                                self.place[who[k]], own[k], label[look[k]])
                found[t[on]] = label[on]
        return found

    def _add(self, ends, sets):
        """New points amid the points `ends` (n, m), where the surfaces of these
        meet, else on the nearest one.  Returns their numbers."""
        start, base = self.place[ends].mean(axis=1), self.base[ends].mean(axis=1)
        normal = unit(self.normal[ends].sum(axis=1))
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
        self.joined = self.joined[parent]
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
        side[either] = np.sign(dot(slope[either], self.was[t[either]]))
        return dot(normal, slope) * side <= FOLDED

    def folded(self, t):
        """Which of the triangles t lie folded: turned against the surface they
        are on, or, for those on several or none, back onto a neighbor."""
        points = self.place.astype(np.float32).astype(float)
        back = self.back[self.faces[t]]
        t, back = t[~back.all(axis=1)], back[~back.all(axis=1)]
        normal = unit(face_normals(points, self.faces[t]))
        on_one = (self.surface[t] >= 0) & ~back.any(axis=1)
        bad = (normal == 0).all(axis=1)
        bad[on_one] |= self._wrong_way(t[on_one], normal[on_one])
        # Inside an exclusive or the surface does not tell which way is right
        k = np.flatnonzero(~on_one | (
            self.surfaces.shape.sides[self.surface[t]] == 0))
        beside = face_normals(points, self.faces[self._beside(t[k]).ravel()])
        turn = dot(unit(beside).reshape(-1, 3, 3), normal[k, None])
        bad[k] |= (turn < BENT).any(axis=1) | (
            dot(normal[k], unit(self.was[t[k]])) < -0.5)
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
                amid[t], self.labels[moved[t], :m], self.base[moved[t]])
            done.append(moved[t[good]])
            self.place[done[-1]] = place[good]
        return np.concatenate(done)

    def finish(self):
        """Cut, slide, and return the triangles that are still bad."""
        for _ in range(CUTS):
            if not self.cut():
                break
        self.settle()
        bad = self.folded(np.arange(len(self.faces)))
        if len(bad):
            piece, inside = self.part(self.faces[bad].ravel())
            piece.settle()
            bad = piece._mend()
            bad = self.take(piece, inside)[bad]
        same = self._around(self._in_one_place())
        return np.union1d(np.union1d(bad, same), self.crossed())

    def _mend(self):
        """Slide points and merge them until no triangle is folded, or nothing
        helps.  Returns those that still are."""
        bad = self._unfold()
        if len(bad) > max(HOPELESS, DENSE * len(self.faces)):
            return bad
        fewest, waited = len(bad), 0
        for _ in range(ROUNDS if self.joining else 0):
            before, tried = (len(self.faces), len(bad)), set()
            bad = np.union1d(bad, self._around(self._in_one_place()))
            if len(bad):
                bad = self._refill(bad)
            for _ in range(MERGES):
                if len(bad) == 0:       # but look at the whole once more
                    break
                bad, any_better = self._merge(bad, tried)
                if not any_better:
                    break
            if (len(self.faces), len(bad)) == before and (
                    not self._other_side(bad)):
                break
            bad = self._unfold()
            if len(bad) == 0:
                break
            waited = 0 if len(bad) < fewest else waited + 1
            fewest = min(fewest, len(bad))
            if waited == 2:
                break
        return bad

    def copy(self):
        """This net, to try things on."""
        net = copy.copy(self)
        # All else is replaced when it changes, and not written to
        net.place, net.labels = self.place.copy(), self.labels.copy()
        if hasattr(self, 'back'):
            net.back = self.back.copy()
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
        net.joined = self.joined[inside]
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
        net.origin = self.origin[inside][net.origin]
        for name in ('was', 'surface', 'calm', 'origin', 'joined'):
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
        moved = [np.empty(0, dtype=np.int64)]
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
            moved.append(who)
            # Beside a corner that moved an edge can wait for the next round
            near = who
            for _ in range(2):
                near = self.faces[self._around(near)].ravel()
            free = free.copy()
            free[near] = False
        return np.concatenate(moved)

    def _unfold(self):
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

    def _other_side(self, bad):
        """Count folded triangles without width, whose corners lie on one edge of
        the part, to the other one of its two surfaces: it may be mended from
        there.  False if there is none."""
        found = False
        self.surface = self.surface.copy()
        for t in bad:
            labels = self.labels[self.faces[t]]
            both = set(labels[0]) & set(labels[1]) & set(labels[2]) - {-1}
            if self.surface[t] in both and len(both) == 2:
                self.surface[t] = (both - {self.surface[t]}).pop()
                found = True
        return found

    def _refill(self, bad):
        """Take the triangles of one plane around a folded one out, and fill the
        hole with others between the points on its rim.  Where the rim does not
        cross itself that always works out.  Returns those still bad."""
        shape, surface = self.surfaces.shape, self.surface
        order = np.argsort(self.faces, axis=None, kind='stable')
        first = np.searchsorted(self.faces.ravel()[order],
                                np.arange(len(self.base) + 1))
        order //= 3
        faces, used, seen, new = self.faces.tolist(), set(), set(), []
        drawn = set()           # edges of the patches filled so far

        def around(points):
            return {int(t) for p in points for t in order[first[p]:first[p + 1]]}

        for b in bad.tolist():
            k = int(surface[b])
            if (b in used or b in seen or k < 0 or not shape.flat[k]
                    or not shape.sides[k] or self._kept(self.faces[b]).any()):
                continue
            _, way = shape.on(self.place[faces[b]][:1], np.array([k]))
            across = np.linalg.svd(way)[2][1:]
            if np.linalg.det(np.vstack([across, way * shape.sides[k]])) < 0:
                across = across[::-1]
            region = {b}
            for grown in range(3):
                region = {t for t in around({p for t in region for p in faces[t]})
                          if surface[t] == k}
                if region & used:
                    break
                if grown == 0:
                    seen |= region      # one try for all the bad ones in it
                rim = self._rim([faces[t] for t in region])
                if rim is None:
                    continue
                if len(rim) > RIM:
                    break
                at = {p: i for i, p in enumerate(rim)}
                taken = {(at[p], at[q]) for t in around(rim) - region
                         for p in faces[t] for q in faces[t]
                         if p in at and q in at}
                taken |= {(at[p], at[q]) for p, q in drawn
                          if p in at and q in at}
                filled = _ears(self.place[rim] @ across.T, taken)
                if filled is not None and not self._farther(
                        np.array(rim)[np.array(filled)],
                        self.faces[list(region)]):
                    used |= region
                    drawn |= {(rim[i], rim[j]) for tri in filled
                              for i in tri for j in tri if i != j}
                    new.append(([[rim[i] for i in tri] for tri in filled], k,
                                self.was[list(region)].sum(axis=0),
                                self.origin[b]))
                    break
        if not new:
            return bad
        keep = np.ones(len(faces), dtype=bool)
        keep[list(used)] = False
        wrong = np.zeros(len(faces), dtype=bool)
        wrong[bad] = True
        self._keep(np.flatnonzero(keep))
        count = [len(tris) for tris, _, _, _ in new]
        for name, values in (
                ('faces', np.concatenate([tris for tris, _, _, _ in new])),
                ('surface', np.repeat([k for _, k, _, _ in new], count)),
                ('was', np.repeat([w for _, _, w, _ in new], count, axis=0)),
                ('origin', np.repeat([o for _, _, _, o in new], count)),
                ('calm', np.zeros(sum(count), dtype=bool)),
                ('joined', np.ones(sum(count), dtype=bool))):
            setattr(self, name, np.concatenate([getattr(self, name), values]))
        return np.flatnonzero(wrong[keep])

    def _farther(self, new, old):
        """Whether a new patch lies farther from the part than the old one did:
        it can cover a gap in the plane that is not on its rim."""
        now, before = (np.minimum(np.abs(self.surfaces.value(
            self.place[tri].mean(axis=1))), self.surfaces.reach).max()
            for tri in (new, old))
        return now > before + 0.05 * self.surfaces.step

    def _rim(self, triangles):
        """The points around a patch of triangles in order; None if it has a
        hole, touches itself, or holds a point inside that must stay."""
        runs = {(t[i], t[(i + 1) % 3]) for t in triangles for i in range(3)}
        after = {a: b for a, b in runs if (b, a) not in runs}
        border = sum((b, a) not in runs for a, b in runs)
        points = {p for t in triangles for p in t}
        n_edges = (len(runs) + border) // 2
        if len(after) != border or len(points) - n_edges + len(triangles) != 1:
            return None
        rim = [next(iter(after))]
        while after[rim[-1]] != rim[0] and len(rim) <= border:
            rim.append(after[rim[-1]])
        if len(rim) != border or self.held[list(points - set(rim))].any():
            return None
        return rim

    def _kept(self, points):
        """Which points are near a place where nothing may be joined."""
        apart = np.linalg.norm(self.base[points][:, None] - self.keep, axis=2)
        return (apart < 4 * self.surfaces.cell).any(axis=1)

    def _merge(self, bad, tried):
        """Pull small folded triangles together: one of their points goes onto
        another that lies on all of its surfaces, and two triangles vanish.  As
        closed as before, where the two points have no neighbors in common but
        those of the two triangles.  Returns those that are still bad, and
        whether something came of it.  `tried` keeps the pairs that failed."""
        some = np.zeros(len(self.base), dtype=bool)
        some[self.faces[bad]] = True
        edges, _ = self.edges_now()
        a, b = edges[some[edges].all(axis=1)].T
        a, b = np.append(a, b), np.append(b, a)         # a goes onto b
        far = np.linalg.norm(self.place[a] - self.place[b], axis=1)
        fine = far < MERGE * self.surfaces.cell
        # The neighbors of a held point are not all here
        fine &= ~(self.held[a] | self.held[b] | self._kept(a))
        for label in self.labels[a].T:
            t = np.flatnonzero(fine & (label >= 0))
            off, _ = self.surfaces.shape.on(self.place[b[t]], label[t])
            fine[t] = np.abs(off) < 2 * self.surfaces.exactly
        fine &= self.labels[a, 0] >= 0
        a, b, far = a[fine], b[fine], far[fine]
        if len(a) == 0:
            return bad, False
        # The neighbors, and the triangles, of the points concerned
        ends = np.vstack([edges, edges[:, ::-1]])
        some[:] = False
        some[a], some[b] = True, True
        ends = ends[some[ends[:, 0]]]
        ends = ends[np.argsort(ends[:, 0], kind='stable')]
        at = np.unique(np.append(a, b))
        around = dict(zip(at.tolist(), (set(x.tolist()) for x in np.split(
            ends[:, 1], np.searchsorted(ends[:, 0], at[1:])))))
        used, pairs = set(), []
        for k in np.argsort(far, kind='stable'):
            one, two = int(a[k]), int(b[k])
            ring = around[one] | around[two]
            if (one, two) not in tried and not ring & used and (
                    len(around[one] & around[two]) == 2):
                used |= ring
                pairs.append((one, two))
        if not pairs:
            return bad, False
        a, b = np.array(pairs).T
        goes = np.arange(len(self.base))
        goes[a] = b
        # Which merger each triangle takes part in; no two share one
        which = np.full(len(self.base), -1)
        which[a] = np.arange(len(a))
        near = self._around(a)
        of = which[self.faces[near]].max(axis=1)
        was_bad = np.isin(near, bad)
        old, old_surface = self.faces[near], self.surface[near]
        self.faces = self.faces.copy()
        self.faces[near] = goes[old]
        gone = (np.diff(np.sort(self.faces[near], axis=1), axis=1) == 0).any(axis=1)
        live = near[~gone]
        self.surface[live] = self.in_common(self.faces[live])
        still = np.isin(near, self.folded(live))
        # Only where it leaves no more bad ones; fewer triangles are a gain
        count = np.bincount(of[still], minlength=len(a))
        better = count <= np.bincount(of[was_bad], minlength=len(a))
        undo = ~better[of]
        self.faces[near[undo]] = old[undo]
        self.surface[near[undo]] = old_surface[undo]
        tried.update(p for p, good in zip(pairs, better) if not good)
        wrong = np.zeros(len(self.faces), dtype=bool)
        wrong[bad] = True
        wrong[near[~undo]] = still[~undo]
        self.joined = self.joined.copy()
        self.joined[near[~undo]] = True
        keep = np.ones(len(self.faces), dtype=bool)
        keep[near[gone & ~undo]] = False
        self._keep(np.flatnonzero(keep))
        return np.flatnonzero(wrong[keep]), better.any()

    def _keep(self, triangles):
        self.faces = self.faces[triangles]
        for name in ('was', 'origin', 'calm', 'surface', 'joined'):
            setattr(self, name, getattr(self, name)[triangles])

    def _in_one_place(self):
        """Points that are in the same place as another."""
        used = np.unique(self.faces)
        return used[self._close(self.place[used])]

    def _close(self, points):
        points = points.astype(np.float32).astype(float)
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

    def _shared_edges(self):
        """Points of joined triangles whose edges another one runs along in
        the same direction: more than two triangles meet there."""
        n = len(self.base)
        some = np.zeros(n, dtype=bool)
        some[self.faces[self.joined]] = True
        near = some[self.faces].sum(axis=1) > 1
        faces, joined = self.faces[near], self.joined[near]
        runs = np.concatenate([faces[:, k] * n + faces[:, (k + 1) % 3]
                               for k in range(3)])
        _, which, count = np.unique(runs, return_inverse=True,
                                    return_counts=True)
        t = np.flatnonzero(count[which] > 1)
        t = t[joined[t % max(len(faces), 1)]]
        return np.unique(runs[t][:, None] // [n, 1] % n)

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
        group[still & ~self.joined] = len(self.surfaces.shape.exact)
        return np.unique(crossings(points, self.faces, self.surfaces.cell,
                                   group, changed))

    def give_back(self, bad):
        """Return points to the mesh from the voxels until all is well.  Returns
        the places where it is not even then, for there triangles were joined
        that lie another way with their points back."""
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
        t = np.flatnonzero(self.back[self.faces].all(axis=1))
        normal = unit(face_normals(self.base, self.faces[t]))
        t = np.append(t[dot(normal, unit(self.was[t])) < -0.5],
                      self.crossed(~self.calm))
        return self.base[self.faces[t]].mean(axis=1)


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
    used, faces = np.unique(net.faces, return_inverse=True)
    return net.place[used].astype(np.float32), faces.reshape(-1, 3)


def _moved(points, faces, tree, spacing):
    start = _Net(_Surfaces(Shape(tree), spacing), points, faces)
    # Most triangles are done now; the rest is a small mesh of its own
    part, inside = start.part(start.busy())
    if inside.any():
        cut, bad = part.finished()
        # Where that failed the mesh stays as it was, and all is cut once more
        for _ in range(LEFT):
            if len(bad) == 0:
                break
            stay = np.unique(part.faces[cut.origin[bad]])
            part.place[stay], part.labels[stay] = part.base[stay], -1
            cut = part.copy()
            bad = cut.finish()
    for tries in range(AGAIN + 1):
        net = start.copy()
        if inside.any():
            bad = net.take(cut, inside)[bad]
        else:
            bad = np.empty(0, dtype=np.int64)
        stuck = np.vstack([net.give_back(bad),
                           net.base[net._shared_edges()]])
        if len(stuck) == 0:
            break
        # Joined triangles got in the way there: once more, and none are joined
        # near those places; at last nowhere, which is sure to do
        part.keep = np.vstack([part.keep, stuck])
        part.joining = tries < AGAIN - 1
        cut = part.copy()
        bad = cut.finish()
    return net
