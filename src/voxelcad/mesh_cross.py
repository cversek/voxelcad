"""Find triangles of a mesh that pass through each other."""
import numpy as np

#: Lengths below this share of the cell size count as touching, not crossing
TOUCH = 1e-6


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _neighbors(low, high, cell, group, changed):
    """Pairs of triangles whose boxes, low to high, overlap: numbers (n, 2).

    A triangle is entered in every cube of size `cell` it reaches into, and
    compared with the others there.  Two of the same group are left out, and
    with `changed` all pairs without a changed triangle."""
    start = low.min(axis=0)
    first = np.floor((low - start) / cell).astype(np.int64)
    count = np.floor((high - start) / cell).astype(np.int64) - first + 1
    total = count.prod(axis=1)
    who = np.repeat(np.arange(len(low)), total)
    nth = np.arange(len(who)) - np.repeat(np.cumsum(total) - total, total)
    wide, deep = count[who, 0], count[who, 1]
    cube = first[who] + np.stack(
        [nth % wide, nth // wide % deep, nth // (wide * deep)], axis=1)
    size = cube.max(axis=0) + 1
    key = cube[:, 0] + size[0] * (cube[:, 1] + size[1] * cube[:, 2])
    order = np.argsort(key, kind='stable')
    key, who = key[order], who[order]
    # Most cubes hold one group, or no change: nothing to compare there
    begin = np.flatnonzero(np.diff(key, prepend=-1))
    group_here = group[who]
    useful = ((np.minimum.reduceat(group_here, begin)
               != np.maximum.reduceat(group_here, begin))
              | (np.minimum.reduceat(group_here, begin) < 0))
    if changed is not None:
        useful &= np.logical_or.reduceat(changed[who], begin)
    keep = np.repeat(useful, np.diff(np.append(begin, len(key))))
    key, who = key[keep], who[keep]
    found, at, step = [np.empty((0, 2), dtype=np.int64)], np.arange(len(key)), 1
    while True:
        at = at[at + step < len(key)]
        at = at[key[at] == key[at + step]]
        if len(at) == 0:
            break
        a, b = who[at], who[at + step]
        fine = (group[a] != group[b]) | (group[a] < 0)
        if changed is not None:
            fine &= changed[a] | changed[b]
        a, b = a[fine], b[fine]
        meet = ((low[a] <= high[b]) & (low[b] <= high[a])).all(axis=1)
        found.append(np.stack([a[meet], b[meet]], axis=1))
        step += 1
    pairs = np.sort(np.concatenate(found), axis=1)
    _, once = np.unique(pairs[:, 0] * len(low) + pairs[:, 1], return_index=True)
    return pairs[once]


def _pierces(start, end, a, b, c, least):
    """Whether segments pass through the inside of triangles a, b, c."""
    normal = np.cross(b - a, c - a)
    off = np.linalg.norm(normal, axis=1) * least
    one, two = _dot(start - a, normal), _dot(end - a, normal)
    through = ((one > off) & (two < -off)) | ((one < -off) & (two > off))
    k = np.flatnonzero(through)
    start, along, a, b, c = start[k], (end - start)[k], a[k], b[k], c[k]
    turns = []
    for p, q in ((a, b), (b, c), (c, a)):
        size = np.linalg.norm(along, axis=1) * np.linalg.norm(q - p, axis=1)
        turn = _dot(along, np.cross(p - start, q - start))
        turns.append(np.where(np.abs(turn) > least * size, np.sign(turn), 0))
    through[k] = np.abs(np.sum(turns, axis=0)) == 3
    return through


def _close_to(low, high, changed):
    """Numbers of the triangles whose boxes can touch that of a changed one."""
    size = (high - low).max()       # so the middles are no farther apart
    place = np.floor((low + high) / (2 * size)).astype(np.int64)
    place -= place.min(axis=0) - 1
    wide = place.max(axis=0) + 2
    key = place @ [1, wide[0], wide[0] * wide[1]]
    around = (np.indices((3, 3, 3)).reshape(3, -1).T - 1) @ [
        1, wide[0], wide[0] * wide[1]]
    near = np.unique(np.unique(key[changed])[:, None] + around)
    return np.flatnonzero(np.isin(key, near))


def crossings(points, faces, cell, group=None, changed=None):
    """Pairs of triangles that pass through each other, as numbers (n, 2).

    Triangles that only touch, share an edge or lie in one plane do not count.

    Args:
        points, faces: the mesh, (n, 3) and (m, 3).
        cell: size of the cubes for the search, about that of a triangle.
        group: number per triangle; two of the same group, 0 or more, are known
            not to cross.
        changed: bool per triangle: look only at pairs with one of these.
    """
    points = np.asarray(points, dtype=float)
    corners = points[faces]
    if group is None:
        group = np.full(len(faces), -1)
    if len(faces) == 0 or (changed is not None and not changed.any()):
        return np.empty((0, 2), dtype=np.int64)
    if changed is not None:
        some = _close_to(corners.min(axis=1), corners.max(axis=1), changed)
        if len(some) < len(faces) // 2:
            return some[crossings(points, faces[some], cell, group[some],
                                  changed[some])]
    pairs = _neighbors(corners.min(axis=1), corners.max(axis=1), cell, group,
                       changed)
    # Most lie to one side of each other's plane
    normal = np.cross(corners[:, 1] - corners[:, 0],
                      corners[:, 2] - corners[:, 0])
    off = TOUCH * cell * np.sqrt(_dot(normal, normal))
    for one, other in ((0, 1), (1, 0)):
        a, b = pairs[:, one], pairs[:, other]
        side = np.stack([_dot(corners[b, k] - corners[a, 0], normal[a])
                         for k in range(3)])
        pairs = pairs[(side.min(axis=0) < -off[a]) & (side.max(axis=0) > off[a])]
    crossed = np.zeros(len(pairs), dtype=bool)
    for one, other in ((0, 1), (1, 0)):
        edge_of, plane = faces[pairs[:, one]], faces[pairs[:, other]]
        shared = (edge_of[:, :, None] == plane[:, None]).any(axis=2)
        for i in range(3):
            j = (i + 1) % 3
            t = np.flatnonzero(~(crossed | shared[:, i] | shared[:, j]))
            crossed[t] = _pierces(points[edge_of[t, i]], points[edge_of[t, j]],
                                  *(points[plane[t, k]] for k in range(3)),
                                  TOUCH * cell)
    return pairs[crossed]


def crossing_places(points, faces, pairs):
    """Where pairs of triangles from crossings() meet, one point (n, 3) each."""
    corners = np.asarray(points, dtype=float)[faces]
    total, count = np.zeros((len(pairs), 3)), np.zeros(len(pairs))
    for one, other in ((0, 1), (1, 0)):
        line, plane = corners[pairs[:, one]], corners[pairs[:, other]]
        normal = np.cross(plane[:, 1] - plane[:, 0], plane[:, 2] - plane[:, 0])
        off = np.stack([_dot(line[:, k] - plane[:, 0], normal)
                        for k in range(3)], axis=1)
        for i in range(3):
            j = (i + 1) % 3
            k = np.flatnonzero(_pierces(line[:, i], line[:, j],
                                        *plane.transpose(1, 0, 2), 0.0))
            share = off[k, i] / (off[k, i] - off[k, j])
            total[k] += line[k, i] + share[:, None] * (line[k, j] - line[k, i])
            count[k] += 1
    # One without: they meet within rounding.  The middle of both will do
    middle = corners[pairs].mean(axis=(1, 2))
    return np.where(count[:, None] > 0,
                    total / np.maximum(count, 1)[:, None], middle)


def cell_for(points, faces):
    """A size of the cubes for crossings() that suits triangles of all sizes."""
    corners = np.asarray(points, dtype=float)[faces]
    box = corners.max(axis=1) - corners.min(axis=1)
    cell = max(float(np.median(box.max(axis=1))), float(box.max()) * 1e-3)
    while (np.floor(box / cell) + 1).prod(axis=1).sum() > 30 * len(faces) + 1e5:
        cell *= 1.5
    return cell
