"""Trees of booleans and transforms against a second evaluator, written from the user guide alone.

The evaluator is three-valued: a point within a hair of a face may count either way, so each node gives
(may be in, may be out). It shares nothing with test_csg_truth.py."""
import warnings

import numpy as np
import pytest

from voxelcad import Cube, Cylinder, Sphere

EPS = 2e-5


def tri(depth):                      # depth > 0 is inside
    return depth >= -EPS, depth <= EPS


class N:
    """My own node: op, kids, and for a leaf its kind, sizes and matrix (part from world)."""
    def __init__(s, op, kids=(), leaf=None, M=None): s.op, s.kids, s.leaf, s.M = op, kids, leaf, M


def leaf_in(n, P):
    kind, a = n.leaf; Q = P @ n.M[:3, :3].T + n.M[:3, 3]
    if kind == 'sphere': return tri(a[0] - np.linalg.norm(Q, axis=1))
    if kind == 'box': lo, hi = a; return tri(np.minimum(Q - lo, hi - Q).min(1))
    h, r1, r2, z0 = a; t = (Q[:, 2] - z0)/h
    return tri(np.minimum(np.minimum(t, 1 - t)*h, r1 + (r2 - r1)*t - np.hypot(Q[:, 0], Q[:, 1])))


def inside(n, P):
    if n.op == 'leaf': return leaf_in(n, P)
    if n.op == 'empty': z = np.zeros(len(P), bool); return z, ~z
    (a1, a0), (b1, b0) = (inside(k, P) for k in n.kids)
    if n.op == '|': return a1 | b1, a0 & b0
    if n.op == '&': return a1 & b1, a0 | b0
    if n.op == '-': return a1 & b0, a0 | b1
    return (a1 & b0) | (a0 & b1), (a1 & b1) | (a0 & b0)


def leaf_box(n):
    """Box of a leaf: the box around its own upright box, moved."""
    kind, a = n.leaf
    if kind == 'sphere': lo, hi = -np.ones(3)*a[0], np.ones(3)*a[0]
    elif kind == 'box': lo, hi = a
    else: h, r1, r2, z0 = a; r = max(r1, r2); lo, hi = np.array([-r, -r, z0]), np.array([r, r, z0+h])
    W = np.linalg.inv(n.M); c = np.array([[x, y, z, 1] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ W.T
    return c[:, :3].min(0), c[:, :3].max(0)


def box(n):
    if n.op == 'leaf': return leaf_box(n)
    if n.op == 'empty': return None
    a, b = (box(k) for k in n.kids)
    if n.op == '-': return a
    if n.op == '&':
        if a is None or b is None: return None
        lo, hi = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
        return (lo, hi) if (lo <= hi).all() else None   # touching parts share a flat box
    if a is None or b is None: return a if b is None else b
    return np.minimum(a[0], b[0]), np.maximum(a[1], b[1])


def moved(n, W):
    """The same part, moved by W: every leaf looks the point up where it came from."""
    if n.op == 'empty': return n
    if n.op == 'leaf': return N('leaf', leaf=n.leaf, M=n.M @ np.linalg.inv(W))
    return N(n.op, tuple(moved(k, W) for k in n.kids))


def inverted(n):
    b = box(n)
    return N('empty') if b is None else N('-', (N('leaf', leaf=('box', b), M=np.eye(4)), n))


def rot(axis, deg):
    a = np.asarray(axis, float); a /= np.linalg.norm(a); t = np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    W = np.eye(4); W[:3, :3] = np.eye(3) + np.sin(t)*K + (1 - np.cos(t))*K @ K; return W


def random_leaf(g, vs):
    k = g.integers(4); q = lambda lo, hi: float(g.integers(lo, hi + 1))/2 if g.random() < .5 else float(g.uniform(lo, hi)/2)
    if k == 0: r = q(2, 8); return Sphere(r, voxel_size=vs), ('sphere', (r,))
    if k == 1:
        s = np.array([q(1, 12) for _ in range(3)]); c = bool(g.integers(2))
        return Cube(list(s), voxel_size=vs, center=c), ('box', (-s/2, s/2) if c else (np.zeros(3), s))
    h, r1, c = q(2, 12), q(1, 6), bool(g.integers(2)); r2 = r1 if k == 2 else q(1, 6)
    m = Cylinder(h, r=r1, voxel_size=vs, center=c) if k == 2 else Cylinder(h, r1=r1, r2=r2, voxel_size=vs, center=c)
    return m, ('cyl', (h, r1, r2, -h/2 if c else 0.))


def random_move(g, m, n):
    k = g.integers(6)
    if k == 0: v = [float(x) for x in (g.integers(-8, 9, 3)/2 if g.random() < .5 else g.uniform(-4, 4, 3))]; W = np.eye(4); W[:3, 3] = v; return m.translate(v), moved(n, W)
    if k in (1, 2, 3):
        d = float(g.choice([90, 180, 45, 30, -90, g.uniform(-180, 180)])); ax = np.eye(3)[k-1]
        return getattr(m, 'rotate_' + 'xyz'[k-1])(d), moved(n, rot(ax, d))
    if k == 4: ax, d = g.normal(size=3), float(g.uniform(-180, 180)); return m.rotate(list(ax), d), moved(n, rot(ax, d))
    s = [float(x) for x in (g.uniform(.5, 1.6, 3) if g.random() < .5 else np.ones(3)*g.uniform(.5, 1.6))]
    return m.scale(s), moved(n, np.diag(s + [1.]))


def random_tree(g, depth, sizes, pool, say):
    if depth == 0 or g.random() < .15:
        if pool and g.random() < .3: say.append('again'); return pool[g.integers(len(pool))]
        vs = sizes[g.integers(len(sizes))]; m, leaf = random_leaf(g, vs); out = m, N('leaf', leaf=leaf, M=np.eye(4)); say.append(leaf[0])
    else:
        (m, a), (o, b) = (random_tree(g, depth-1, sizes, pool, say) for _ in range(2)); op = '|&-^'[g.integers(4)]; say.append(op)
        out = {'|': lambda: m | o, '&': lambda: m & o, '-': lambda: m - o, '^': lambda: m ^ o}[op](), N(op, (a, b))
    m, n = out
    if g.random() < .15 and box(n) is not None: m, n = ~m, inverted(n); say.append('~')
    for _ in range(g.integers(3)): m, n = random_move(g, m, n); say.append('move')
    if g.random() < .2: m.render_volume(); say.append('rendered')
    pool.append((m, n)); return m, n


def bits(model):
    model.render_volume(); gr = model.grid; r = [int(x) for x in gr.res_vector]
    V = np.unpackbits(np.asarray(model.voxel_data, dtype=np.uint8).ravel(), bitorder='big')[:r[0]*r[1]*r[2]].reshape(r, order='F').astype(bool)
    ax = [lo + (np.arange(k) + .5)*(hi - lo)/k for (lo, hi), k in zip((gr.xlim, gr.ylim, gr.zlim), r)]
    return V, ax


def compare(m, n, g):
    """(voxels wrongly filled, wrongly empty, points of the part outside the grid, voxels filled)"""
    V, ax = bits(m); P = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); v = V.ravel()
    may_in = np.empty(len(P), bool); may_out = may_in.copy()
    for i in range(0, len(P), 400000): may_in[i:i+400000], may_out[i:i+400000] = inside(n, P[i:i+400000])
    lo, hi = (np.array([float(l[k]) for l in (m.grid.xlim, m.grid.ylim, m.grid.zlim)]) for k in (0, 1))
    Q = g.uniform(lo - 6, hi + 6, (60000, 3)); out = ((Q < lo - 1e-6) | (Q > hi + 1e-6)).any(1)
    lost = int((out & ~inside(n, Q)[1]).sum())
    return int((v & ~may_in).sum()), int((~v & ~may_out).sum()), lost, int(v.sum())


@pytest.mark.parametrize('sizes', [[.3], [.25, .4, .33]], ids=['one voxel size', 'unequal voxel sizes'])
@pytest.mark.parametrize('block', range(4))
def test_a_random_tree_fills_the_voxels_that_the_guide_says(block, sizes):
    """Shared operands, `~` under transforms, and parts rendered on the way are all in here."""
    for seed in range(1000*block, 1000*block + 12):
        g, said = np.random.default_rng(seed), []
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            part, mine = random_tree(g, int(g.integers(1, 5)), sizes, [], said)
            filled, empty, outside, _ = compare(part, mine, g)
        assert (filled, empty, outside) == (0, 0, 0), (
            f"seed {seed}: {filled} voxels filled and {empty} empty that shouldn't be, {outside} points of the "
            f"part outside its grid: {' '.join(said)}")
