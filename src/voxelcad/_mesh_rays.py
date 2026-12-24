"""How thick is the material of a closed mesh, and how wide are its gaps?

The question is asked with rays, so nothing here depends on a voxel size.

Take a point on the surface and go straight into the material until the ray
leaves it.  If the surface there faces the opposite way, within OPPOSED
degrees, the ray crossed a wall, a web, a neck or a wire, and its length is the
thickness.  If not, the two faces meet in an edge or a corner: for a wedge of
angle a, the two differ from opposite by just a.  The same ray outwards measures
a gap, a slot or a hole.

Where a ray must start
----------------------
The thinnest place lies between two points where the surface can't be moved
along to get closer.  Such a point is one of two things.

- A point on a face, where the direction is the normal.  Each triangle sends a
  ray from its middle.  Triangles are cut first until no edge is longer than
  SPACING times the limit.  The middle of a triangle is within 2/3 of its
  longest edge of any of its points, so each round patch as wide as the limit
  holds a start.  Around the thinnest places the triangles are cut further.
- A point on a crease that points into the material: the bottom of a V groove,
  the inner corner of a step, the tip of a drilled hole.  There the direction
  lies anywhere between the normals of the faces.  Creases and tips send a fan of
  rays, and two of them are measured against each other.
"""
import numpy as np

#: Faces that differ from opposite by less than this many degrees enclose a
#: thickness; by more, an edge.  So a wedge of this angle is where edges begin.
OPPOSED = 30.0
#: Longest edge of a cut triangle, as a share of the limit.  With 3/4 its middle
#: is within half the limit from each of its points.
SPACING = 0.75
#: Triangles are cut into no more than about this many.  Those of the mesh are
#: never skipped.  A block of 89 x 89 x 100 mm then gets edges of 0.4 mm.
MOST_STARTS = 2_000_000
#: Faces that meet at more than this many degrees make a crease.
CREASE = 20.0
#: Triangles that bend by less than this make one patch.
PATCH = 10.0
#: Places looked at again more closely, and how often.
CLOSER, ROUNDS = 2_000, 5
#: Directions tried from a tip.
FAN = 64
#: Something is a wire where it is narrower than this many times its thickness.
WIRE_WIDTH = 2.5
#: Rays that look for it.  With 8, the narrow way across a neck in a groove
#: narrower than the neck is lost between two of them.
ACROSS = 32
#: A place up to this many times as thick belongs to the same sheet.
SAME = 1.25


def _dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def _unit(a):
    length = np.linalg.norm(a, axis=1, keepdims=True)
    return np.divide(a, length, out=np.zeros_like(a), where=length > 0)


def _cut(corners, longest, most):
    """Halve triangles (n, 3, 3) at their longest edge until all are short.

    Returns the pieces and the number of the triangle each comes from.
    """
    area = 0.5 * np.linalg.norm(np.cross(
        corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    # A piece has between 1/4 and 1/8 of the square of its longest edge
    longest = max(longest, np.sqrt(6 * area.sum() / most))
    parent = np.arange(len(corners))
    done, parents = [], []
    while len(corners):
        edges = np.linalg.norm(corners - np.roll(corners, -1, axis=1), axis=2)
        short = edges.max(axis=1) <= longest
        done.append(corners[short])
        parents.append(parent[short])
        corners, parent, edges = corners[~short], parent[~short], edges[~short]
        corners = np.vstack(_halves(corners, edges))
        parent = np.concatenate([parent, parent])
    done, parents = np.concatenate(done), np.concatenate(parents)
    order = np.argsort(parents, kind='stable')      # neighbours together: fast
    return done[order], parents[order]


def _halves(corners, edges):
    turn = (edges.argmax(axis=1)[:, None] + np.arange(3)) % 3
    a, b, c = np.moveaxis(np.take_along_axis(corners, turn[:, :, None], 1), 1, 0)
    middle = (a + b) / 2
    return np.stack([a, middle, c], 1), np.stack([middle, b, c], 1)


def _between(p, q, r, s):
    """The closest points of the segments p-q and r-s, all (n, 3)."""
    u, v, w = q - p, s - r, p - r
    a, b, c, d, e = _dot(u, u), _dot(u, v), _dot(v, v), _dot(u, w), _dot(v, w)
    with np.errstate(divide='ignore', invalid='ignore'):
        slant = a * c - b * b
        x = np.where(slant > 1e-9 * a * c, (b * e - c * d) / slant, 0.5)
        x = np.clip(x, 0, 1)
        y = np.where(c > 0, (b * x + e) / c, 0.0)
        y = np.clip(y, 0, 1)
        x = np.where(a > 0, np.clip((b * y - d) / a, 0, 1), 0.0)
    return p + x[:, None] * u, r + y[:, None] * v


class Surface:
    """A closed mesh to send rays through.

    mesh and faces, (m, 3), are what mesh_repair._welded() returns.

    Decimation leaves folds: a triangle lies upside down between its neighbours,
    or a very low one stands on edge.  Neither is a wall 0.00004 mm thick.  A
    triangle on its back that is small beside its neighbours, and a flat patch
    lower than `detail`, face the way the surface around does.
    """

    def __init__(self, mesh, faces, detail=0.0):
        from vtkmodules.vtkCommonDataModel import vtkStaticCellLocator
        self.points = np.asarray(mesh.points, dtype=np.float64)
        self.faces = np.asarray(faces, dtype=np.int64)
        self.corners = self.points[self.faces]
        low, high = self.points.min(axis=0), self.points.max(axis=0)
        self.size = float(np.linalg.norm(high - low))
        #: Rays start this far off the surface: more than float32 rounds
        self.skin = 16 * np.finfo('float32').eps * max(
            float(np.abs(self.points).max()), self.size)
        self._mesh = mesh
        self._locator = vtkStaticCellLocator()
        self._locator.SetDataSet(mesh)
        self._locator.SetNumberOfCellsPerNode(1)        # half the time
        self._locator.BuildLocator()
        self._normals(detail)
        self._creases()

    def _normals(self, detail):
        a, b, c = np.moveaxis(self.corners, 1, 0)
        across = np.cross(b - a, c - a)
        double = np.linalg.norm(across, axis=1)
        edges = np.linalg.norm(self.corners - np.roll(self.corners, -1, axis=1),
                               axis=2)
        self._true_normals = _unit(across)
        self.longest = edges.max(axis=1)
        #: So narrow that rounding decides which way they face
        self.sliver = double <= self.skin * self.longest
        f, n = self.faces, len(self.points)
        start = f.ravel(order='F')
        end = np.roll(f, -1, axis=1).ravel(order='F')
        face = np.tile(np.arange(len(f)), 3)
        order = np.argsort(np.minimum(start, end) * n + np.maximum(start, end),
                           kind='stable')
        one, two = order.reshape(-1, 2).T       # closed: each edge has two
        #: Each edge is used once each way if all triangles face alike
        self.alike = bool(np.all(start[one] == end[two]))
        self.edges = np.column_stack([start[one], end[one]])
        self._sides = a, b = face[one], face[two]
        self._double_area = double
        self.low = low = self._low_patches(double, a, b, detail)
        # A few times over, since folds can lie side by side
        self.normals = self._true_normals
        for _ in range(4):
            directions = double[:, None] * self.normals
            around = self._add_up(directions, a, b)
            total = np.linalg.norm(around, axis=1)
            on_its_back = (_dot(around, self.normals) < -0.5 * total) & (
                double < 0.5 * total)
            self.normals = np.where((low | on_its_back)[:, None],
                                    _unit(directions + around), self.normals)
        #: Triangles that face elsewhere than the surface they are in
        self.fold = self.sliver | (_dot(self.normals, self._true_normals) < 0.9)

    def _low_patches(self, double, a, b, detail):
        """Triangles in patches lower than `detail`.  A patch is what bends by
        less than PATCH degrees from one triangle to the next, so that the
        narrow facets of a fine round part are one, and not low."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        flat = _dot(self._true_normals[a], self._true_normals[b]) > np.cos(
            np.radians(PATCH))
        n, patch = connected_components(coo_matrix(
            (np.ones(flat.sum(), bool), (a[flat], b[flat])), (len(double),) * 2),
            directed=False)
        low, high = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        for k in range(3):
            np.minimum.at(low, patch, self.corners[:, k])
            np.maximum.at(high, patch, self.corners[:, k])
        extent = np.linalg.norm(high - low, axis=1)
        return (np.bincount(patch, double, n) < detail * extent)[patch]

    @staticmethod
    def _add_up(directions, a, b):
        """For each triangle the sum over its neighbours.  a and b are the two
        sides of the edges that count."""
        total = np.zeros_like(directions)
        for one, other in ((a, b), (b, a)):
            for axis in range(3):
                total[:, axis] += np.bincount(
                    one, directions[other, axis], len(total))
        return total

    def _blend(self, directions, a, b):
        """The mean direction of the triangles around, two steps far."""
        for _ in range(2):
            directions = directions + self._add_up(directions, a, b)
        return _unit(directions)

    def _creases(self):
        start, end = self.edges.T
        a, b = self._sides
        p, q = self.points[start], self.points[end]
        along = _unit(q - p)
        into_a = np.cross(self.normals[a], along)
        into_b = np.cross(along, self.normals[b])
        cosine = np.clip(_dot(self.normals[a], self.normals[b]), -1, 1)
        angle = np.arccos(cosine)
        sure = ~(self.sliver[a] | self.sliver[b])
        length = np.linalg.norm(q - p, axis=1)
        # Which way the surface faces, over the wobble of a mesh from voxels
        flow = sure & (angle < np.radians(45))
        self.facing = self._blend(self._double_area[:, None] * self.normals,
                                  a[flow], b[flow])
        # How far a round surface through its corners rises over a triangle
        smooth = sure & (angle <= np.radians(CREASE))
        self.rough = np.zeros(len(self.faces))
        for side in (a, b):
            width = self._double_area[side] / np.maximum(length, 1e-300)
            np.maximum.at(self.rough, side[smooth],
                          (width * np.tan(angle) / 8)[smooth])
        # Creases: hollow ones matter to the material, raised ones to the gaps
        self._crease = {}
        sharp = sure & (angle > np.radians(CREASE)) & (length > self.skin) & ~(
            self.low[a] | self.low[b])
        hollow = _dot(self.normals[a], into_b) > 0
        middle = self.normals[a] + self.normals[b]
        tips = self._tips()
        for sign, mine in ((-1, sharp & hollow), (1, sharp & ~hollow)):
            self._crease[sign] = dict(
                p=p[mine], q=q[mine], one=self.normals[a[mine]],
                two=self.normals[b[mine]], angle=angle[mine],
                into=np.stack([into_a[mine], into_b[mine], along[mine],
                               -along[mine]], 1),
                middle=_unit(middle[mine]), tips=tips[sign])

    def _tips(self):
        """Corners where the faces around differ from their mean by more than
        CREASE, sorted by whether they point into the material (-1) or out."""
        n = len(self.points)
        good = ~(self.sliver | self.low)
        mean = np.zeros((n, 3))
        for k in range(3):
            for axis in range(3):
                mean[:, axis] += np.bincount(
                    self.faces[good, k], self.normals[good, axis], n)
        mean = _unit(mean)
        off = np.zeros(n)
        for k in range(3):
            v = self.faces[good, k]
            np.maximum.at(off, v, 1 - _dot(mean[v], self.normals[good]))
        pointed = off > 1 - np.cos(np.radians(CREASE))
        # The ways along the surface: the edges, and the middle of each face
        at, rays = [], []
        for k in range(3):
            mine = np.flatnonzero(pointed[self.faces[:, k]])
            corner = self.corners[mine]
            here = corner[:, k]
            after, before = (_unit(corner[:, (k + i) % 3] - here) for i in (1, 2))
            at.append(np.repeat(self.faces[mine, k], 2))
            rays.append(np.stack([after, _unit(np.cross(
                self.normals[mine], after - before))], 1).reshape(-1, 3))
        at, rays = np.concatenate(at), np.concatenate(rays)
        order = np.argsort(at, kind='stable')
        at, rays = at[order], rays[order]
        number = np.cumsum(pointed) - 1
        owner, mean = number[at], mean[pointed]
        rise = np.zeros(pointed.sum())
        np.add.at(rise, owner, _dot(rays, mean[owner]))
        tips = {}
        for sign, mine in ((-1, rise > 0), (1, rise < 0)):
            renumber = np.cumsum(mine) - 1
            keep = mine[owner]          # in the order of their owners
            tips[sign] = dict(p=self.points[pointed][mine], mean=mean[mine],
                              owner=renumber[owner[keep]], into=rays[keep])
        return tips

    # --- rays ---

    def cast(self, starts, ways, reach):
        """The first hit of each ray: its distance (inf for none) and triangle.
        reach is a length, or one per ray."""
        from vtkmodules.vtkCommonCore import mutable
        from vtkmodules.vtkCommonDataModel import vtkGenericCell
        n = len(starts)
        reach = np.broadcast_to(np.asarray(reach, dtype=float), n)
        far, hit = np.full(n, np.inf), np.full(n, -1)
        t, part, cell = mutable(0.0), mutable(0), mutable(-1)
        x, inside, generic = [0.0] * 3, [0.0] * 3, vtkGenericCell()
        ask, tolerance = self._locator.IntersectWithLine, self.skin / 64
        for at in range(0, n, 100_000):
            block = slice(at, at + 100_000)
            a = starts[block]
            b = a + ways[block] * reach[block, None]
            for i, (p, q) in enumerate(zip(a.tolist(), b.tolist()), at):
                if ask(p, q, tolerance, t, x, inside, part, cell, generic):
                    far[i], hit[i] = t, cell
        return far * reach, hit

    def inside_out(self, starts, normals):
        """Of these points just off the surface, on the side a normal points
        to: which lie in material?  None does, unless shells cross or face the
        wrong way.  Counts the shells around by the crossings to the far end."""
        from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
        points, cells = vtkPoints(), vtkIdList()
        rng = np.random.default_rng(0)
        wrong = np.ones(len(starts), bool)
        a = starts + self.skin * normals
        # A ray may run along an edge and count it twice, so ask three times
        for _ in range(3):
            left = np.flatnonzero(wrong)
            way = _unit(normals[left] + 0.7 * _unit(
                rng.normal(size=(len(left), 3))))
            b = a[left] + 2 * self.size * way
            for i, p, q, d in zip(left, a[left].tolist(), b.tolist(), way):
                self._locator.IntersectWithLine(p, q, self.skin / 64, points,
                                                cells)
                hit = [cells.GetId(k) for k in range(cells.GetNumberOfIds())]
                wrong[i] = np.sign(self._true_normals[hit] @ d).sum() != 0
        return wrong

    def shells_cross(self, shell):
        """Does an edge of one shell go through another?  shell numbers the
        shell of each triangle."""
        from vtkmodules.vtkCommonCore import vtkIdList, vtkPoints
        numbers, shell = np.unique(shell, return_inverse=True)
        of_point = np.full(len(self.points), -1)
        of_point[self.faces] = shell[:, None]
        p, q = (self.points[self.edges[:, k]] for k in (0, 1))
        mine = of_point[self.edges[:, 0]]
        low, high = np.minimum(p, q), np.maximum(p, q)
        # Only edges in the box of another shell.  With many shells, all.
        many = len(numbers) > 100
        near = np.full(len(p), many)
        for one in range(0 if many else len(numbers)):
            box = self.points[of_point == one]
            near |= (mine != one) & np.all(
                (high >= box.min(axis=0)) & (low <= box.max(axis=0)), axis=1)
        points, cells = vtkPoints(), vtkIdList()
        for a, b, own in zip(p[near].tolist(), q[near].tolist(),
                             mine[near].tolist()):
            self._locator.IntersectWithLine(a, b, self.skin / 64, points, cells)
            if any(shell[cells.GetId(k)] != own
                   for k in range(cells.GetNumberOfIds())):
                return True
        return False


# --- thin places ------------------------------------------------------------

class Chords:
    """Lines across thin places: where they start, their way, their length, how
    far off it may be, and whether they start on a crease or a tip."""
    FIELDS = 'start', 'way', 'length', 'slack', 'crease'

    def __init__(self, start, way, length, slack, crease):
        self.start, self.way = start, way
        self.length, self.slack = length, slack
        self.crease = np.broadcast_to(crease, len(length))

    @classmethod
    def none(cls):
        return cls(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0),
                   np.zeros(0), False)

    def __len__(self):
        return len(self.length)

    def __getitem__(self, which):
        return Chords(*(getattr(self, name)[which] for name in self.FIELDS))

    @classmethod
    def join(cls, parts):
        return cls(*(np.concatenate([getattr(p, name) for p in parts])
                     for name in cls.FIELDS))


def _off(surface, ways, hit):
    """Degrees between a ray and the outward normal where it ends, measured so
    that 0 is a face square to the ray.  180 where nothing was hit."""
    off = np.full(len(hit), 180.0)
    ok = hit >= 0
    ok[ok] = ~surface.sliver[hit[ok]]
    off[ok] = np.degrees(np.arccos(np.clip(np.abs(
        _dot(ways[ok], surface.normals[hit[ok]])), 0, 1)))
    return off


def _from_faces(surface, sign, limits, reach):
    """Chords from the triangles, and starts whose first hit makes no sense."""
    corners, parent = _cut(surface.corners[~surface.sliver],
                           SPACING * min(limits), MOST_STARTS)
    parent = np.flatnonzero(~surface.sliver)[parent]
    found, odd = [], []
    for i in range(ROUNDS + 1):
        normal = surface.normals[parent]
        way = sign * normal
        start = corners.mean(axis=1)
        far, hit = surface.cast(start + surface.skin * way, way, reach)
        far += surface.skin
        off = _off(surface, way, hit)
        # Both the ray and the surface around must say so.  On a rough wire a ray
        # can start askew and cut off a part of it only.
        ok = (off < OPPOSED) & (
            _dot(surface.facing[parent], surface.facing[hit])
            < -np.cos(np.radians(OPPOSED)))
        # Going in, the first face is met from behind; going out, from in front
        wrong = (hit >= 0) & (off < 80)
        wrong[wrong] = sign * _dot(way[wrong], surface.normals[hit[wrong]]) > 0
        odd.append(np.column_stack([start, normal])[
            wrong & ~surface.fold[parent]])
        ok &= ~wrong
        found.append(Chords(start[ok], way[ok], far[ok],
                            surface.rough[parent[ok]] + surface.rough[hit[ok]],
                            False))
        if i == ROUNDS or not len(parent):
            break
        # Look closer where part of a triangle may be thinner than its middle
        radius = np.linalg.norm(corners - start[:, None], axis=2).max(axis=1)
        lower = np.full(len(far), np.inf)
        lower[ok] = far[ok] - radius[ok] * np.tan(np.radians(off[ok]))
        least = min((c.length.min() for c in found if len(c)), default=np.inf)
        again = lower < least - 1e-3 * reach
        for limit in limits:
            again |= (lower < limit) & (far >= limit)
        again = np.flatnonzero(again)
        again = again[np.argsort(lower[again], kind='stable')[:CLOSER]]
        rim = np.flatnonzero((hit >= 0) & (off >= OPPOSED) & (off < 80)
                             & ~wrong & (radius > 0.01 * reach))
        rim = rim[::4 * len(rim) // CLOSER + 1]
        again = np.concatenate([again, rim])
        corners, parent = corners[again], parent[again]
        for _ in range(2):
            edges = np.linalg.norm(
                corners - np.roll(corners, -1, axis=1), axis=2)
            corners = np.vstack(_halves(corners, edges))
            parent = np.concatenate([parent, parent])
    return Chords.join(found), np.concatenate(odd)


def _steepness(crease, lines, tips, ways):
    """Degrees by which ways lean from the free side of a crease or a tip over
    the surface next to it; 0 if the surface nowhere comes along.

    One way for each of `lines`, numbers of creases, or of `tips`.
    """
    if tips is None:
        lean = np.einsum('ijk,ik->ij', crease['into'][lines], ways).max(axis=1)
    else:
        around = crease['tips']['into']         # any number for each tip
        many = np.bincount(crease['tips']['owner'],
                           minlength=len(crease['tips']['p']))
        first, many = (np.cumsum(many) - many)[tips], many[tips]
        rows = np.repeat(np.arange(len(tips)), many)
        at = np.repeat(first - np.cumsum(many) + many, many) + np.arange(len(rows))
        lean = np.zeros(len(tips))
        np.maximum.at(lean, rows, _dot(around[at], ways[rows]))
    return np.degrees(np.arcsin(np.clip(lean, 0, 1)))


def _from_creases(surface, sign, limits, reach):
    """Chords that start on a crease or a tip and end on a face."""
    crease = surface._crease[sign]
    p, q = crease['p'], crease['q']
    # A fan between the two normals, along pieces of a quarter of the limit
    fan = np.maximum(1, np.ceil(np.degrees(crease['angle']) / CREASE).astype(int) - 1)
    pieces = np.maximum(1, np.ceil(np.linalg.norm(q - p, axis=1)
                                   / (0.25 * min(limits))).astype(int))
    each = np.repeat(np.arange(len(p)), fan * pieces)
    k = np.arange(len(each)) - np.repeat(np.cumsum(fan * pieces)
                                         - fan * pieces, fan * pieces)
    along = (k // fan[each] + 0.5) / pieces[each]
    turn = (k % fan[each] + 1) / (fan[each] + 1) * crease['angle'][each]
    side = _unit(crease['two'] - _dot(crease['one'], crease['two'])[:, None]
                 * crease['one'])
    way = sign * (np.cos(turn)[:, None] * crease['one'][each]
                  + np.sin(turn)[:, None] * side[each])
    start = p[each] + along[:, None] * (q - p)[each]
    # From a tip in all directions it may point to: about 18 degrees apart
    tips = crease['tips']
    n = len(tips['p'])
    height = (np.arange(FAN) + 0.5) / FAN
    turn = np.arange(FAN) * np.pi * (3 - np.sqrt(5))
    axis = sign * tips['mean']
    x = _unit(np.cross(axis, np.eye(3)[np.abs(axis).argmin(axis=1)]))
    y = np.cross(axis, x)
    ways = (height[:, None, None] * axis + np.sqrt(1 - height ** 2)[:, None, None]
            * (np.cos(turn)[:, None, None] * x + np.sin(turn)[:, None, None] * y))
    ways = np.vstack([axis[None], ways])
    owner = np.tile(np.arange(n), len(ways))
    ways = ways.reshape(-1, 3)
    good = _steepness(crease, None, owner, ways) < 10
    owner = owner[good]
    start = np.vstack([start, tips['p'][owner]])
    way = np.vstack([way, ways[good]])
    if not len(start):
        return Chords.none()
    found = []
    for square in (False, True):
        far, hit = surface.cast(start + 2 * surface.skin * way, way, reach)
        far += 2 * surface.skin
        off = _off(surface, way, hit)
        ok = off < (5 if square else 15)
        ok[ok] = sign * _dot(way[ok], surface.normals[hit[ok]]) < 0
        # A ray askew through a round part is a little short
        askew = far[ok] * (1 - np.cos(np.radians(off[ok])))
        found.append(Chords(start[ok], way[ok], far[ok],
                            surface.rough[hit[ok]] + askew, True))
        if square:
            break
        # Again, square to the face that was hit, if the crease allows it
        ok = off < OPPOSED + CREASE
        turned = np.zeros_like(way)
        turned[ok] = -sign * surface.normals[hit[ok]]
        ok &= np.concatenate([
            _steepness(crease, each, None, turned[:len(each)]),
            _steepness(crease, None, owner, turned[len(each):])]) < 5
        start, way = start[ok], turned[ok]
    return Chords.join(found)


def _crease_to_crease(surface, sign, limits, reach):
    """Chords between two creases or tips, such as the bottoms of two
    grooves on both sides of a plate."""
    from scipy.spatial import cKDTree
    crease = surface._crease[sign]
    tips = crease['tips']
    p, q = crease['p'], crease['q']
    pieces = np.maximum(1, np.ceil(np.linalg.norm(q - p, axis=1)
                                   / (0.5 * min(limits))).astype(int))
    each = np.repeat(np.arange(len(p)), pieces)
    k = np.arange(len(each)) - np.repeat(np.cumsum(pieces) - pieces, pieces)
    step = ((q - p) / pieces[:, None])[each]
    a = np.vstack([p[each] + k[:, None] * step, tips['p']])
    b = np.vstack([p[each] + (k + 1)[:, None] * step, tips['p']])
    n = len(each)
    middle = np.vstack([crease['middle'][each], tips['mean']])
    if len(a) < 2:
        return Chords.none()

    def steepness(which, way):
        line = which < n
        steep = np.empty(len(which))
        steep[line] = _steepness(crease, each[which[line]], None, way[line])
        steep[~line] = _steepness(crease, None, which[~line] - n, way[~line])
        return steep

    centre = (a + b) / 2
    radius = reach + np.linalg.norm(b - a, axis=1).max()
    found = []
    # In slabs, so that a mesh full of creases doesn't fill the memory
    order = np.argsort(centre[:, 0], kind='stable')
    for at in range(0, len(order), 20_000):
        mine = order[at:at + 20_000]
        end = np.searchsorted(centre[order, 0],
                              centre[mine[-1], 0] + radius, side='right')
        others = order[at:end]
        pairs = cKDTree(centre[others]).query_pairs(radius,
                                                    output_type='ndarray')
        pairs = pairs[pairs.min(axis=1) < len(mine)]
        for some in np.array_split(pairs, len(pairs) // 1_000_000 + 1):
            i, j = others[some[:, 0]], others[some[:, 1]]
            x, y = _between(a[i], b[i], a[j], b[j])
            length = np.linalg.norm(y - x, axis=1)
            way = _unit(y - x)
            ok = (length > 8 * surface.skin) & (length < reach)
            ok &= (sign * _dot(way, middle[i]) > 0) & (
                sign * _dot(way, middle[j]) < 0)
            i, j, x, way, length = (v[ok] for v in (i, j, x, way, length))
            steep = steepness(i, way) + steepness(j, -way)
            ok = steep < 10
            # Across a ring of facets, a line a little askew is a little short
            slack = length * (1 - np.cos(np.radians(steep)))
            found.append(Chords(x[ok], way[ok], length[ok], slack[ok], True))
    # Something may lie between the two.  Then it is closer still to one of
    # them, so that the thinnest place is found all the same.
    return Chords.join(found)


def _cubes(points, size):
    """A number for each point: that of the cube of this size it lies in."""
    cube = np.floor(points / size)
    cube = (cube - cube.min(axis=0)).astype(np.int64)
    _, y, z = cube.max(axis=0) + 1
    return (cube[:, 0] * y + cube[:, 1]) * z + cube[:, 2]


def _thinnest_per_place(chords, size):
    """One chord for each cube of this size, with the least length in it.  Where
    one from a face is as short to 2%, it is that one, as it says more clearly
    what lies around."""
    if not len(chords):
        return chords
    cube = _cubes(chords.start + 0.5 * chords.length[:, None] * chords.way, size)
    order = np.argsort(chords.length, kind='stable')
    _, first, which = np.unique(cube[order], return_index=True,
                                return_inverse=True)
    least = chords[order[first]]
    rank = np.empty(len(order), np.int64)
    rank[order] = which
    order = np.argsort(chords.length * np.where(chords.crease, 1.02, 1),
                       kind='stable')
    _, first = np.unique(rank[order], return_index=True)
    best = chords[order[first]]
    best.length, best.slack = least.length, least.slack
    best.crease = best.crease | least.crease
    return best


def thin_places(surface, limits, outside=False):
    """Chords shorter than about the largest of the limits, through material
    or, with outside=True, through gaps.  One for each small region.

    Returns (chords, odd): odd holds starts and normals of rays whose first hit
    faced the wrong way, which happens where shells cross.
    """
    sign = 1 if outside else -1
    limits = [x for x in limits if x > 0]
    if not limits:
        return Chords.none(), np.zeros((0, 6))
    reach = 1.25 * max(limits)
    faces, odd = _from_faces(surface, sign, limits, reach)
    chords = Chords.join([faces, _from_creases(surface, sign, limits, reach),
                          _crease_to_crease(surface, sign, limits, reach)])
    return _thinnest_per_place(chords, 0.5 * max(limits)), odd


def _around(way):
    """ACROSS directions at right angles to each way, (ACROSS, n, 3)."""
    x = _unit(np.cross(way, np.eye(3)[np.abs(way).argmin(axis=1)]))
    y = np.cross(way, x)
    turn = (np.arange(ACROSS) * 2 * np.pi / ACROSS)[:, None, None]
    return np.cos(turn) * x + np.sin(turn) * y


def _narrow(surface, middle, ways, t):
    """Is one of the lines through each middle short enough for a wire?"""
    limit = WIRE_WIDTH * t
    half = ACROSS // 2
    narrow = np.zeros(len(t), bool)
    # A line is long already if one half of it is: that spares the other half
    one = surface.cast(np.tile(middle, (half, 1)), ways[:half].reshape(-1, 3),
                       np.tile(limit, half))[0]
    line, at = np.divmod(np.flatnonzero(np.isfinite(one)), len(t))
    two = surface.cast(middle[at], ways[line + half, at], limit[at])[0]
    narrow[at[one[line * len(t) + at] + two < limit[at]]] = True
    return narrow


def _walk(surface, at, way, ahead, t):
    """Walk 3 t ahead between two faces, keeping to the middle.  Returns where
    that ends, the way across there, and where the faces stayed as close."""
    alike = np.ones(len(t), bool)
    for _ in range(4):
        ahead = _unit(ahead - _dot(ahead, way)[:, None] * way)
        free, _ = surface.cast(at, ahead, 1.5 * t)
        at = at + np.minimum(0.75 * t, free / 2)[:, None] * ahead
        up, one = surface.cast(at, way, 2 * t)
        down, two = surface.cast(at, -way, 2 * t)
        alike &= up + down < SAME * t
        up, down = (np.where(alike, x, 0) for x in (up, down))
        at = at + ((up - down) / 2)[:, None] * way
        square = _unit(surface.normals[one] - surface.normals[two])
        turn = alike & (_dot(square, way) > np.cos(np.radians(45)))
        way = np.where(turn[:, None], square, way)
    return at, way, alike


def are_wires(surface, chords, size):
    """Is it narrow across, too?  One answer for each chord through material.

    In a cube of this size one chord is asked first.  If it is part of a sheet,
    so are those beside it in the same layer that are as long.
    """
    if not len(chords) or size <= 0:
        return np.zeros(0, bool)
    middle = chords.start + 0.5 * chords.length[:, None] * chords.way
    order = np.argsort(chords.crease, kind='stable')    # those of faces first
    _, first, inverse = np.unique(_cubes(middle, size)[order], return_index=True,
                                  return_inverse=True)
    first, cube = order[first], np.empty(len(order), np.int64)
    cube[order] = inverse
    wires = np.zeros(len(chords), bool)
    wires[first] = _across_wires(surface, chords[first])
    asked = first[cube]
    alike = ~wires[asked] & (np.abs(_dot(chords.way, chords.way[asked])) > 0.97)
    alike &= np.abs(_dot(middle - middle[asked], chords.way[asked])
                    ) < 0.25 * chords.length[asked]
    alike &= np.abs(chords.length - chords.length[asked]
                    ) < 0.05 * chords.length[asked]
    alike[first] = True
    left = np.flatnonzero(~alike)
    wires[left] = _across_wires(surface, chords[left])
    return wires


def _across_wires(surface, chords):
    t, way = chords.length, chords.way
    middle = chords.start + 0.5 * t[:, None] * way
    ways = _around(way)
    narrow = _narrow(surface, middle, ways, t)
    # Where a wire meets a block, a line from crease to crease lies just in the
    # face of the block, and so does what crosses it.  Step aside.
    for k in range(0, ACROSS, ACROSS // 8):
        at = np.flatnonzero(chords.crease & ~narrow)
        narrow[at] = _narrow(surface, middle[at] + 0.1 * t[at, None]
                             * ways[k, at], ways[:, at], t[at])
    # A sheet is narrow near its corners too.  Look a little further on, each
    # way: where it is just as thin and wide as well, it is a sheet.
    for k in range(0, ACROSS, 2):
        at = np.flatnonzero(narrow)
        at = at[np.isinf(surface.cast(middle[at], ways[k, at], t[at])[0])]
        end, over, alike = _walk(surface, middle[at], way[at], ways[k, at],
                                 t[at])
        at = at[alike]
        narrow[at] = _narrow(surface, end[alike], _around(over[alike]), t[at])
    return narrow


def widths_of_wires(surface, chords):
    """The chords of wires, measured through the middle of the wire.

    On a rough mesh a ray can start askew and cut off a side of a round wire.
    Where the surface at its ends is not square to it, move it to the middle.
    One between creases is exact as it is.
    """
    if not len(chords):
        return chords
    t, way = chords.length, chords.way
    middle = chords.start + 0.5 * t[:, None] * way
    lean = np.zeros(len(t))
    for sign in (1, -1):
        hit = surface.cast(middle, sign * way, t)[1]
        lean = np.maximum(lean, np.where(hit >= 0, 1 - np.abs(
            _dot(way, surface.facing[hit])), 0))
    at = np.flatnonzero(~chords.crease & (lean > 1 - np.cos(np.radians(8))))
    middle, way, t = middle[at], way[at], t[at]
    # Along the wire it goes on the longest
    ways = _around(way)
    far = surface.cast(np.tile(middle, (ACROSS, 1)), ways.reshape(-1, 3),
                       np.tile(6 * t, ACROSS))[0].reshape(ACROSS, len(at))
    both = np.minimum(far, 6 * np.tile(t, (ACROSS, 1)))
    both = both[:ACROSS // 2] + both[ACROSS // 2:]
    side = ways[(both.argmax(axis=0) + ACROSS // 4) % ACROSS, np.arange(len(at))]
    up, down = (surface.cast(middle, s * side, 2 * t)[0] for s in (1, -1))
    fine = np.isfinite(up + down)
    middle[fine] += ((up[fine] - down[fine]) / 2)[:, None] * side[fine]
    width = sum(surface.cast(middle, s * way, t)[0] for s in (1, -1))
    # Such a ray misses no more than this
    fine &= (width > t) & (width < t / np.cos(np.radians(OPPOSED)))
    length = chords.length.copy()
    length[at[fine]] = width[fine]
    return Chords(chords.start, chords.way, length, chords.slack, chords.crease)
