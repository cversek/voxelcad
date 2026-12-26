"""Wall thickness, thin-wall removal, plaster flow and pore sizes.

Shapes with a known answer, and small random volumes checked against slow
versions that place every ball at every position, one voxel at a time.  The
slow versions share no code with voxelcad.mfg.
"""
import itertools
import subprocess
import sys
from collections import deque
from fractions import Fraction

import numpy as np
import pytest

from voxelcad import Cube, Cylinder, GyroidCube, Sphere, mfg
from voxelcad.mfg import (measure_wall_thickness, open_thin_walls,
                          plaster_flow_check, pore_stats)
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

METRICS = ["euclidean", "chessboard"]
#: Voxel sizes: cubes, flat, long and three different edges
SIZES = [(1, 1, 1), (1, 1, 2), (2, 1, 1), (2, 3, 5)]


# --- slow reference, in exact arithmetic ------------------------------------

def ref_balls(h, shape):
    """[(diameter, half, radius^2, width)], as the module text defines them."""
    h = [Fraction(v) for v in h]
    out = []
    for d in sorted({n * v for v, m in zip(h, shape)
                     for n in range(1, m + 1)}):
        for half in itertools.product((False, True), repeat=3):
            # The narrowest odd or even number of voxels that makes up d
            width = [next(w for w in itertools.count(2 if p else 1, 2)
                          if w * v >= d) for v, p in zip(h, half)]
            r2 = (d / 2)**2
            for i in range(3):
                r2 = max(r2, ((width[i] - 1) * h[i] / 2)**2 + sum(
                    (h[j] / 2)**2 for j in range(3) if j != i and half[j]))
            if all(w <= m for w, m in zip(width, shape)):
                out.append((d, half, r2, width))
    return out


def ref_offsets(h, shape, half):
    """Squared distance from a centre to the voxel at each index offset."""
    axes = [((np.arange(-n - 1, n + 2) - (0.5 if p else 0)) * float(v))**2
            for n, p, v in zip(shape, half, h)]
    return axes[0][:, None, None] + axes[1][None, :, None] + axes[2]


def ref_centres(V, h, half):
    """Yield (centre index, squared distances to all voxels, room)."""
    shape = V.shape
    table = ref_offsets(h, shape, half)
    # The nearest place outside the grid is an obstacle too
    big = np.pad(~V, 1, constant_values=True)
    for c in np.ndindex(*shape):
        at = tuple(slice(n - i, 2 * n + 2 - i) for n, i in zip(shape, c))
        dist = table[at]                    # voxels -1 .. n
        yield c, dist[1:-1, 1:-1, 1:-1], dist[big].min()


def ref_thickness(V, h, metric="euclidean"):
    T = np.zeros(V.shape)
    rooms = {}
    for d, half, r2, width in ref_balls(h, V.shape):
        if metric == "chessboard" and any(
                w != -(-d // Fraction(v)) for w, v in zip(width, h)):
            continue
        key = tuple(half)
        if key not in rooms:
            rooms[key] = list(ref_centres(V, h, half))
        for c, dist, room in rooms[key]:
            if room <= float(r2) * (1 + 1e-12):
                continue
            if metric == "chessboard":
                lo = [i - (w - 1) // 2 for i, w in zip(c, width)]
                if min(lo) < 0 or any(l + w > n for l, w, n
                                      in zip(lo, width, V.shape)):
                    continue
                if not V[tuple(slice(l, l + w)
                               for l, w in zip(lo, width))].all():
                    continue
            ball = (dist < room * (1 - 1e-12) if metric == "euclidean"
                    else dist <= float(r2) * (1 + 1e-12))
            T[ball] = np.maximum(T[ball], float(d))
    return T


def random_volume(seed, shape=(9, 8, 7), fill=0.75):
    """Blobs rather than noise, so that balls of several sizes fit."""
    rng = np.random.default_rng(seed)
    x = rng.random(shape)
    for axis in range(3):
        for _ in range(1 + seed % 2):
            x = x + np.roll(x, 1, axis)
    return x < np.quantile(x, fill)


def slab(n, axis, shape=(24, 24, 24), at=5):
    V = np.zeros(shape, dtype=bool)
    where = [slice(None)] * 3
    where[axis] = slice(at, at + n)
    V[tuple(where)] = True
    return V


# --- thickness ---------------------------------------------------------------

@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("n", range(1, 9))
def test_slab_measures_its_voxels(n, axis, metric):
    """Odd or even, along every axis, over the whole depth of the wall."""
    V = slab(n, axis)
    T = measure_wall_thickness(V, 0.1, metric)
    middle = [12, 12, 12]
    middle[axis] = slice(5, 5 + n)
    np.testing.assert_allclose(T[tuple(middle)], n * 0.1, rtol=1e-6)
    assert T.max() == pytest.approx(n * 0.1)
    assert not T[~V].any()


@pytest.mark.parametrize("h", [(0.2, 0.3, 0.5), (0.1, 0.2, 0.2),
                               (0.3, 0.1, 0.1), (0.2999, 0.3, 0.301)])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_slab_with_voxels_that_are_not_cubes(h, axis):
    shape = tuple(int(3.2 / v) for v in h)
    middle = [m // 2 for m in shape]
    for n in range(1, 6):
        V = slab(n, axis, shape, at=0)
        middle[axis] = slice(0, n)
        T = measure_wall_thickness(V, h)
        np.testing.assert_allclose(T[tuple(middle)], n * h[axis], rtol=1e-6)


@pytest.mark.parametrize("diameter", [4, 5, 7.5, 10, 15])
@pytest.mark.parametrize("centre", [15.5, 16.0, 15.8])
def test_sphere_and_cylinder(diameter, centre):
    """At most 1.6 voxels low wherever the shape lies on the grid."""
    g = np.indices((32, 32, 32)) - centre
    for dims in (3, 2):
        V = (g[:dims]**2).sum(axis=0) <= (diameter / 2)**2
        T = measure_wall_thickness(V, 1.0)
        assert diameter - 1.6 <= np.median(T[V]) <= T.max() <= diameter + 0.2


@pytest.mark.parametrize("normal", [(1, 1, 0), (1, 0, 1), (1, 1, 1),
                                    (1, 2, 0), (1, 2, 3), (-3, 1, 5)])
@pytest.mark.parametrize("t", [3.0, 4.6, 6.0, 8.0])
def test_oblique_wall_is_right_to_one_voxel(normal, t):
    u = np.array(normal) / np.linalg.norm(normal)
    g = np.indices((36, 36, 36)) - 17.5
    V = np.abs(np.tensordot(u, g, 1) - 0.13) <= t / 2
    core = V & ((g**2).sum(axis=0) < 6**2)
    T = measure_wall_thickness(V, 1.0)[core]
    assert T.min() >= np.floor(t) and T.max() <= t + 1.0
    # The chessboard distance reads such a wall as thinner
    box = measure_wall_thickness(V, 1.0, "chessboard")[core]
    if t >= 6:
        assert np.median(box) < T.min()


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("h", SIZES + [(0.31, 0.7071, 0.5)])
@pytest.mark.parametrize("seed", range(4))
def test_thickness_against_every_ball_in_every_place(seed, h, metric):
    V = random_volume(seed)
    np.testing.assert_allclose(
        measure_wall_thickness(V, h, metric), ref_thickness(V, h, metric))


@pytest.mark.parametrize("size", [0.35, 0.7, 0.1])
@pytest.mark.parametrize("n", [2, 3, 4, 6, 7, 12])
def test_a_wall_of_exactly_min_wall_stays_with_a_float32_voxel(size, n):
    """A grid keeps its voxel size as float32, a little off what was asked."""
    V, h = slab(n, 0), float(np.float32(size))
    opened, stats = open_thin_walls(V, h, n * size)
    assert opened[5:5 + n, 6:-6, 6:-6].all() and stats['retained_fraction'] > 0.6
    assert not open_thin_walls(V, h, (n + 0.01) * size)[0].any()


@pytest.mark.parametrize("n", range(1, 11))
def test_the_corner_of_a_cube_measures_three_voxels_at_most(n):
    """The ball counts whole, with the room up to the next empty voxel."""
    T = measure_wall_thickness(np.ones((n, n, n), dtype=bool), 1.0)
    assert T[0, 0, 0] == min(n, 3) and T.max() == n


@pytest.mark.parametrize("h", SIZES)
@pytest.mark.parametrize("seed", range(6))
def test_euclidean_is_never_below_chessboard(seed, h):
    V = random_volume(seed, (14, 13, 12), 0.85)
    assert (measure_wall_thickness(V, h) >=
            measure_wall_thickness(V, h, "chessboard")).all()


def test_euclidean_and_chessboard_differ_on_a_diagonal_wall():
    i, j, _ = np.indices((30, 30, 10))
    V = np.abs(i - j) <= 5
    middle = (15, 15, 5)
    assert (measure_wall_thickness(V, 1.0)[middle] >
            measure_wall_thickness(V, 1.0, "chessboard")[middle])


@pytest.mark.parametrize("h", SIZES)
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("cap", [1.0, 2.5, 4.0, 1000.0])
def test_max_thickness_only_cuts_off_the_top(seed, h, cap):
    V = random_volume(seed, (14, 13, 12), 0.85)
    T = measure_wall_thickness(V, h)
    C = measure_wall_thickness(V, h, max_thickness=cap)
    thin = T < cap
    np.testing.assert_array_equal(C[thin], T[thin])
    assert (C[~thin] >= cap).all() and (C <= T).all()


def test_sweep_matches_scipy():
    """The distance transform against scipy's, for ball centres on voxels."""
    edt = pytest.importorskip("scipy.ndimage").distance_transform_edt
    V = random_volume(3, (20, 21, 22), 0.95)
    h = np.array([0.2, 0.3, 0.5])
    a, dtype = mfg._weights(h)
    half, room = next(mfg._rooms(V, a, dtype, mfg._limit(V.shape, a)))
    assert half == (False, False, False)
    want = edt(np.pad(V, 1), sampling=h)[1:-1, 1:-1, 1:-1]
    # room counts half voxels; the longest edge is sqrt(max(a)) units
    got = np.sqrt(room / 4 / max(a)) * 0.5
    np.testing.assert_allclose(got, want, rtol=1e-6)


# --- opening -----------------------------------------------------------------

@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("n", range(2, 8))
def test_opening_keeps_min_wall_and_removes_one_voxel_less(n, axis, metric):
    kept, _ = open_thin_walls(slab(n, axis), 0.1, n * 0.1, metric)
    middle = [12, 12, 12]
    middle[axis] = slice(None)
    np.testing.assert_array_equal(kept[tuple(middle)],
                                  slab(n, axis)[tuple(middle)])
    gone, stats = open_thin_walls(slab(n - 1, axis), 0.1, n * 0.1, metric)
    assert not gone.any()
    assert stats['sub_spec_before'] == 1.0
    assert stats['retained_fraction'] == 0.0


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("h", SIZES)
@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("min_wall", [2, 3.5, 5])
def test_opening_invariants_on_random_volumes(seed, h, metric, min_wall):
    V = random_volume(seed, (15, 14, 13), 0.85)
    before = V.copy()
    once, stats = open_thin_walls(V, h, min_wall, metric)
    np.testing.assert_array_equal(V, before)        # input untouched
    twice, _ = open_thin_walls(once, h, min_wall, metric)
    np.testing.assert_array_equal(twice, once)      # idempotent
    assert not (once & ~V).any()                    # subset
    assert stats['sub_spec_after'] == 0.0           # self-validating
    assert stats['retained_fraction'] == pytest.approx(once.sum() / V.sum())
    assert stats['sub_spec_before'] == pytest.approx(1 - once.sum() / V.sum())
    T = measure_wall_thickness(V, h, metric)
    if metric == "euclidean":
        np.testing.assert_array_equal(once, T >= min_wall)
        assert (measure_wall_thickness(once, h)[once] >= min_wall).all()
    else:
        assert once[T >= min_wall].all()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("h", SIZES)
def test_chessboard_opening_is_the_union_of_boxes(seed, h):
    V = random_volume(seed)
    want = np.zeros_like(V)
    width = [-(-3 // v) for v in h]
    for c in itertools.product(*(range(n - w + 1)
                                 for n, w in zip(V.shape, width))):
        box = tuple(slice(i, i + w) for i, w in zip(c, width))
        if V[box].all():
            want[box] = True
    got, _ = open_thin_walls(V, h, 3, "chessboard")
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("seed", range(4))
def test_opening_removes_more_for_a_thicker_wall(seed):
    V = random_volume(seed, (15, 14, 13), 0.85)
    opened = [open_thin_walls(V, 1.0, w)[0] for w in range(1, 9)]
    np.testing.assert_array_equal(opened[0], V)
    for wider, narrower in zip(opened[1:], opened):
        assert not (wider & ~narrower).any()


def test_chessboard_cannot_have_every_invariant():
    """A box of min_wall: kept by boxes, but no ball fills its corner.

    So a chessboard thickness that never exceeds the Euclidean one must read
    less than min_wall there, although the opening rightly keeps the corner.
    """
    V = np.zeros((14, 14, 14), dtype=bool)
    V[3:11, 3:11, 3:11] = True
    opened, stats = open_thin_walls(V, 1.0, 8, "chessboard")
    np.testing.assert_array_equal(opened, V)
    assert stats['sub_spec_after'] == 0.0
    assert measure_wall_thickness(V, 1.0)[3, 3, 3] < 8
    assert measure_wall_thickness(V, 1.0, "chessboard")[3, 3, 3] < 8


def test_solid_at_the_border_ends_there():
    """Outside the grid is empty: a full grid is a block of its own size."""
    V = np.ones((6, 20, 20), dtype=bool)
    T = measure_wall_thickness(V, 1.0)
    assert (T[:, 10, 10] == 6).all()
    np.testing.assert_array_equal(
        T, measure_wall_thickness(np.pad(V, 4), 1.0)[4:-4, 4:-4, 4:-4])
    assert not open_thin_walls(V, 1.0, 7)[0].any()
    # Padding with solid says that the part goes on
    assert open_thin_walls(np.pad(V, 4, mode='edge'), 1.0, 7)[0].any()


def test_thick_block_is_left_alone_but_for_its_edges():
    V = np.zeros((40, 40, 40), dtype=bool)
    V[4:36, 4:36, 4:36] = True
    opened, stats = open_thin_walls(V, 1.0, 6)
    lost = np.argwhere(V & ~opened)
    # Lost voxels lie within two voxels of two faces at once
    near = (np.minimum(lost - 4, 35 - lost) < 2).sum(axis=1)
    assert len(lost) and (near >= 2).all()
    assert stats['retained_fraction'] > 0.98


def test_largest_component_shows_a_part_falling_apart():
    V = np.zeros((52, 16, 16), dtype=bool)
    V[2:14, 2:14, 2:14] = True
    V[26:50, 2:14, 2:14] = True
    V[14:26, 7:9, 2:14] = True      # joined by a web of two voxels
    _, stats = open_thin_walls(V, 1.0, 4)
    assert stats['largest_component_before'] == 1.0
    assert stats['largest_component_fraction'] == pytest.approx(
        2 / 3, abs=0.02)
    _, stats = open_thin_walls(V, 1.0, 2)
    assert stats['largest_component_fraction'] == 1.0


# --- plaster -----------------------------------------------------------------

def ref_trapped(S, E, h, dia, pad, everywhere=False):
    """Walk a ball of diameter dia in from the outside, or put it everywhere
    that it has room."""
    P = np.pad(S, pad)
    reached = np.zeros_like(P)
    for d, half, r2, _ in ref_balls(h, (pad,) * 3):
        if d != dia:
            continue
        table = ref_offsets(h, P.shape, half)
        solid = np.argwhere(P)
        room = np.full(P.shape, float(pad)**2 * max(h)**2)
        for c in np.ndindex(*P.shape):
            i = solid - c + np.array(P.shape) + 1
            if len(i):
                room[c] = min(room[c], table[i[:, 0], i[:, 1], i[:, 2]].min())
        ok = room > float(r2)
        seen = np.zeros_like(ok)
        seen[0, 0, 0] = True
        queue = deque([(0, 0, 0)])
        if everywhere:
            queue = deque(map(tuple, np.argwhere(ok)))
            seen = ok.copy()
        while queue:
            c = queue.popleft()
            at = tuple(slice(n + 1 - i, 2 * n + 1 - i)
                       for n, i in zip(P.shape, c))
            reached |= table[at] < room[c]
            for axis, step in itertools.product(range(3), (-1, 1)):
                b = list(c)
                b[axis] += step
                b = tuple(b)
                if (0 <= b[axis] < P.shape[axis]) and ok[b] and not seen[b]:
                    seen[b] = True
                    queue.append(b)
    inner = (slice(pad, -pad),) * 3
    return E & ~S & ~reached[inner]


def ref_sealed(S):
    """Void that no path from voxel to voxel leads out of."""
    P = np.pad(S, 1)
    out = np.zeros_like(P)
    out[0, 0, 0] = True
    queue = deque([(0, 0, 0)])
    while queue:
        c = queue.popleft()
        for axis, step in itertools.product(range(3), (-1, 1)):
            b = tuple(n + step * (i == axis) for i, n in enumerate(c))
            if (0 <= b[axis] < P.shape[axis]) and not P[b] and not out[b]:
                out[b] = True
                queue.append(b)
    return ~(P | out)[1:-1, 1:-1, 1:-1]


@pytest.mark.parametrize("h", [(1, 1, 1), (1, 1, 2)])
@pytest.mark.parametrize("dia", [1, 2, 3])
@pytest.mark.parametrize("seed", range(3))
def test_plaster_against_a_ball_walked_in(seed, dia, h):
    S = random_volume(seed, (7, 6, 6), 0.45)
    E = np.ones_like(S)
    E[0] = False
    got = plaster_flow_check(S, E, h, dia, return_map=True)
    want = ref_trapped(S, E, h, dia, 6)
    np.testing.assert_array_equal(got['trapped'], want)
    assert got['trapped_pct'] == pytest.approx(
        100 * want.sum() / (E & ~S).sum())
    narrow = ref_trapped(S, E, h, dia, 6, everywhere=True) & ~ref_sealed(S)
    np.testing.assert_array_equal(got['blocked'], want & ~narrow)
    assert got['narrow_pct'] == pytest.approx(
        100 * narrow.sum() / (E & ~S).sum())


def test_a_pocket_is_told_from_a_place_too_narrow_for_the_ball():
    """A room of 14 voxels with a neck of 3, and beside it an open slot of 2."""
    S = _hollow()
    S[:3, 8:11, 8:11] = False
    S = np.concatenate([S, np.ones((6, 20, 20), dtype=bool)])
    S[22:24] = False
    E = np.ones_like(S)
    room = np.zeros_like(S)
    room[3:17, 3:17, 3:17] = True
    passes = plaster_flow_check(S, E, 1.0, 3.0, return_map=True)
    assert passes['blocked_pct'] == 0.0 and not passes['blocked'].any()
    assert passes['narrow_pct'] == passes['trapped_pct'] > 0    # the slot
    stuck = plaster_flow_check(S, E, 1.0, 4.0, return_map=True)
    assert stuck['blocked'][room].mean() > 0.9
    # Beside the room only the end of the neck, where the ball looks in
    assert set(map(tuple, np.argwhere(stuck['blocked'] & ~room))) <= set(
        itertools.product((2,), range(8, 11), range(8, 11)))
    assert stuck['trapped'][22:24, 4:16, 4:16].all()      # not its open rim
    assert stuck['blocked_pct'] + stuck['narrow_pct'] == pytest.approx(
        stuck['trapped_pct'])


def test_blocked_and_narrow_across_the_ranges_of_balls():
    """A ball above FIRST_REACH is looked at in two rounds; both must agree
    on what is a pocket."""
    S = _hollow(wall=2, n=30)
    S[:2, 15, 15] = False       # a vent, or it would be sealed for any ball
    r = plaster_flow_check(S, np.ones_like(S), 1.0, 20.0)
    assert r['trapped_pct'] > 99.99 and 70 < r['blocked_pct'] < 99
    r = plaster_flow_check(S, np.ones_like(S), 1.0, 27.0)
    assert r['blocked_pct'] == 0.0 and r['narrow_pct'] > 99.99


@pytest.mark.parametrize("h", SIZES)
@pytest.mark.parametrize("seed", range(4))
def test_larger_plaster_never_traps_less(seed, h):
    """Exactly, voxel by voxel, also across the rounds of _reached()."""
    S = random_volume(seed, (16, 15, 14), 0.25 + 0.05 * seed)
    E = np.ones_like(S)
    last, last_pct = np.zeros_like(S), 0.0
    for dia in np.linspace(0.5, 75, 30):
        r = plaster_flow_check(S, E, h, dia, return_map=True)
        assert not (last & ~r['trapped']).any()
        assert 0 <= last_pct <= r['trapped_pct'] <= 100
        assert r['accessible_pct'] == 100 - r['trapped_pct']
        last, last_pct = r['trapped'], r['trapped_pct']
    assert last_pct == 100.0


def test_larger_plaster_never_traps_less_with_large_balls():
    """A cone: the larger the ball, the less deep it gets.

    The sizes cover three rounds of _reached(), which end at 16 and 32.
    """
    x, y, z = np.indices((44, 44, 14))
    S = np.hypot(x - 21.3, y - 22) > 1.4 * z
    E = np.ones_like(S)
    last, seen = np.zeros_like(S), set()
    for dia in (6, 7, 13, 14, 15, 16, 17, 18, 19, 30, 31, 32, 33, 34, 35, 44):
        t = plaster_flow_check(S, E, 1.0, dia, return_map=True)['trapped']
        assert not (last & ~t).any(), dia
        last = t
        seen.add(int(t.sum()))
    assert len(seen) > 8


def test_what_is_too_narrow_for_a_ball_is_too_narrow_for_a_larger_one():
    """A tall cone, closed but for a pinhole: all of it is trapped, and less
    and less of it is a pocket.  The sizes lie on both sides of the first round of _reached()."""
    x, y, z = np.indices((44, 44, 36))
    S = np.pad(np.hypot(x - 21.3, y - 22) > 0.6 * z, 1, constant_values=True)
    S[22, 22, -1] = False
    last, seen = np.zeros_like(S), set()
    for dia in (6, 13, 14, 15, 16, 17, 18, 19, 21):
        r = plaster_flow_check(S, np.ones_like(S), 1.0, dia, return_map=True)
        assert r['trapped_pct'] > 99.99
        narrow = r['trapped'] & ~r['blocked']
        assert not (last & ~narrow).any(), dia
        last = narrow
        seen.add(int(narrow.sum()))
    assert len(seen) > 3


def _hollow(wall=3, n=20):
    S = np.ones((n, n, n), dtype=bool)
    S[wall:-wall, wall:-wall, wall:-wall] = False
    return S


@pytest.mark.parametrize("dia", [0.05, 0.1, 0.5, 5.0])
def test_sealed_cavity_traps_everything(dia):
    r = plaster_flow_check(_hollow(), np.ones((20,) * 3, bool), 0.1, dia)
    assert (r['trapped_pct'], r['accessible_pct']) == (100.0, 0.0)
    assert (r['blocked_pct'], r['narrow_pct']) == (100.0, 0.0)


def test_a_sealed_slot_finer_than_the_ball_is_a_pocket():
    """The ball fits into neither slot, but one of them is open."""
    S = np.ones((20, 20, 20), dtype=bool)
    S[5:7, 3:17, 3:17] = False
    S[12:14, 3:17, 3:] = False      # open at one side
    r = plaster_flow_check(S, np.ones_like(S), 1.0, 6.0, return_map=True)
    want = np.zeros_like(S)
    want[5:7, 3:17, 3:17] = True
    np.testing.assert_array_equal(r['blocked'], want)
    assert r['narrow_pct'] > 40


def test_cavity_open_only_along_an_edge_is_sealed():
    """Two solid voxels that share an edge leave no gap."""
    S = np.ones((3, 3, 1), dtype=bool)
    S[1, 1, 0] = S[0, 0, 0] = False
    S = np.concatenate([np.ones_like(S), S, np.ones_like(S)], axis=2)
    r = plaster_flow_check(S, np.ones_like(S), 1.0, 1.0, return_map=True)
    assert r['trapped'][1, 1, 1] and not r['trapped'][0, 0, 1]


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("throat", [2, 3, 4, 5])
def test_throat_lets_a_ball_of_its_own_width_pass(throat, axis):
    S = _hollow()
    S[:3, 8:8 + throat, 8:8 + throat] = False
    S = np.moveaxis(S, 0, axis)
    E = np.ones_like(S)
    fits = plaster_flow_check(S, E, 0.1, throat * 0.1)
    assert fits['trapped_pct'] < 2.0
    stuck = plaster_flow_check(S, E, 0.1, (throat + 1) * 0.1, return_map=True)
    assert stuck['trapped'][3:-3, 3:-3, 3:-3].all()


def _bars(n=24, period=8, bar=3):
    """Lattice of square bars along x, y and z, open on all sides."""
    on = np.arange(n) % period < bar
    x, y, z = on[:, None, None], on[None, :, None], on[None, None, :]
    return (x & y) | (y & z) | (x & z)


def test_open_lattice_traps_nothing():
    S = _bars()
    E = np.ones_like(S)
    assert plaster_flow_check(S, E, 1.0, 1.0)['trapped_pct'] == 0.0
    assert plaster_flow_check(S, E, 1.0, 3.0)['trapped_pct'] < 1.0
    # Bars leave gaps of 5; a larger ball only touches the outer layers
    r = plaster_flow_check(S, E, 1.0, 6.0, return_map=True)
    np.testing.assert_array_equal(r['trapped'][3:16, 3:16, 3:16],
                                  ~S[3:16, 3:16, 3:16])


def test_only_void_inside_the_envelope_counts():
    S = np.pad(_hollow(), 5)
    E = np.pad(np.ones((20,) * 3, bool), 5)
    assert plaster_flow_check(S, E, 1.0, 2.0)['trapped_pct'] == 100.0
    everything = plaster_flow_check(S, np.ones_like(S), 1.0, 2.0)
    assert 0 < everything['trapped_pct'] < 100
    # No void at all
    full = np.ones((5, 5, 5), dtype=bool)
    with pytest.warns(UserWarning, match='no void in the envelope'):
        assert plaster_flow_check(full, full, 1.0, 2.0) == {
            'trapped_pct': 0.0, 'accessible_pct': 100.0,
            'blocked_pct': 0.0, 'narrow_pct': 0.0}
    with pytest.raises(ValueError, match='envelope is empty'):
        plaster_flow_check(full, ~full, 1.0, 2.0)


@pytest.mark.parametrize('bad', [np.nan, np.inf])
def test_an_array_with_holes_is_not_taken_for_solid(bad):
    field = np.zeros((6, 6, 6))
    field[2, 2, 2] = bad
    with pytest.raises(ValueError, match='neither solid nor empty'):
        measure_wall_thickness(field, 1.0)


# --- pores -------------------------------------------------------------------

@pytest.mark.parametrize("h", SIZES)
@pytest.mark.parametrize("seed", range(4))
def test_pore_stats_against_every_ball(seed, h):
    S = random_volume(seed, fill=0.35)
    E = np.ones_like(S)
    E[:, 0] = False
    r = pore_stats(S, E, h)
    assert 0 < r['p5'] <= r['median'] <= r['max']
    void = E & ~S
    sizes = np.sort(ref_thickness(void, h)[void])
    assert r['max'] == pytest.approx(sizes[-1])
    assert r['median'] == pytest.approx(sizes[int(np.ceil(len(sizes) / 2)) - 1])
    assert r['p5'] == pytest.approx(sizes[int(np.ceil(len(sizes) * .05)) - 1])


def test_pore_stats_of_two_known_pores():
    """A wide round pore and a narrow channel."""
    g = np.indices((30, 30, 60))
    S = (g[0] - 15)**2 + (g[1] - 15)**2 + (g[2] - 15)**2 > 10.4**2
    S[13:17, 13:17, 25:55] = False
    r = pore_stats(S, np.ones_like(S), 0.1)
    assert r['max'] == pytest.approx(2.1, abs=0.101)
    assert r['median'] == r['max']
    assert r['p5'] == pytest.approx(0.4)


def test_no_pores():
    full = np.ones((5, 5, 5), dtype=bool)
    assert pore_stats(full, full, 1.0) == {'median': 0, 'p5': 0, 'max': 0}


# --- input -------------------------------------------------------------------

def test_model_and_array_give_the_same():
    model = GyroidCube(6.0, center=True, thresh1=-0.4, thresh2=0.4,
                       voxel_size=0.2)
    model.render_volume()
    V, h = model._unpack_volume(), model.grid.voxel_size_vector
    np.testing.assert_array_equal(measure_wall_thickness(model),
                                  measure_wall_thickness(V, h))
    opened, stats = open_thin_walls(model, None, 0.6)
    np.testing.assert_array_equal(opened, open_thin_walls(V, h, 0.6)[0])
    # The result can go back into a model
    again = VoxelModel(grid=model.grid, voxel_data=opened)
    assert open_thin_walls(again, None, 0.6)[1]['sub_spec_before'] == 0.0
    with pytest.raises(ValueError, match="not the voxel size"):
        measure_wall_thickness(model, 0.1)


def test_envelope_as_a_model():
    envelope = Cylinder(h=6, r=3, center=True, voxel_size=0.2)
    solid = GyroidCube(6.0, center=True, thresh1=-0.4, thresh2=0.4,
                       voxel_size=0.2) & envelope
    r = plaster_flow_check(solid, envelope, None, 0.4)
    envelope.render_volume()
    arrays = (solid._unpack_volume(), envelope._unpack_volume(),
              solid.grid.voxel_size_vector)
    assert r == plaster_flow_check(*arrays, 0.4)
    assert pore_stats(solid, envelope) == pore_stats(*arrays)
    # A smaller envelope is drawn on the grid of the solid
    small = Sphere(2, voxel_size=0.2)
    r = plaster_flow_check(solid, small, None, 0.4, return_map=True)
    assert r['trapped'].shape == solid._voxel_shape
    with pytest.raises(ValueError, match="larger than the grid"):
        pore_stats(solid, Cube(9, center=True, voxel_size=0.2))


def test_an_envelope_larger_than_what_is_left_of_the_solid():
    """A boolean leaves out empty space, but its operands reach into it."""
    lattice = GyroidCube(6.0, center=True, thresh1=-0.4, thresh2=0.4,
                         voxel_size=0.1)
    solid, envelope = lattice & Sphere(1.5, voxel_size=0.1), Cube(
        6, center=True, voxel_size=0.1)
    lattice.render_volume()
    ball = np.unpackbits(Sphere(1.5, voxel_size=0.1).render_on_grid(
        lattice.grid))[:lattice._unpack_volume().size].reshape(
            lattice._voxel_shape, order='F').astype(bool)
    arrays = (lattice._unpack_volume() & ball, np.pad(
        np.ones((60, 60, 60), bool), 1), lattice.grid.voxel_size_vector)
    r = plaster_flow_check(solid, envelope, None, 1.0, return_map=True)
    want = plaster_flow_check(*arrays, 1.0, return_map=True)
    assert solid.grid.res_vector.max() < 62
    assert r['trapped_pct'] == want['trapped_pct'] > 0
    assert r['trapped'].shape == solid._voxel_shape
    assert r['trapped'].sum() == want['trapped'].sum()
    assert pore_stats(solid, envelope) == pore_stats(*arrays)


def test_model_with_a_size_that_is_not_whole_voxels():
    """The real voxel size counts, not the one asked for."""
    plate = Cube([4.0, 4.0, 1.0], voxel_size=0.3)
    size = plate.grid.voxel_size_vector.astype(float)
    assert size[2] < size[0] < 0.3
    T = measure_wall_thickness(plate)
    n = plate._unpack_volume()[7, 7].sum()
    assert T.max() == pytest.approx(n * size[2])


def test_empty_and_tiny_volumes():
    V = np.zeros((4, 5, 6), dtype=bool)
    assert not measure_wall_thickness(V, 1.0).any()
    opened, stats = open_thin_walls(V, 1.0, 2.0)
    assert not opened.any() and stats['sub_spec_before'] == 0.0
    V[1, 1, 1] = True
    assert measure_wall_thickness(V, 0.5).max() == 0.5
    one = np.ones((1, 1, 1), dtype=bool)
    assert measure_wall_thickness(one, (1, 2, 3)).max() == 1.0


@pytest.mark.parametrize("call, message", [
    (lambda V: measure_wall_thickness(V), "voxel_size is needed"),
    (lambda V: measure_wall_thickness(V, 0), "voxel_size must be"),
    (lambda V: measure_wall_thickness(V, (1, 2)), "voxel_size must be"),
    (lambda V: measure_wall_thickness(V[0], 1), "3D boolean array"),
    (lambda V: measure_wall_thickness(V, 1, "cityblock"), "distance must be"),
    (lambda V: open_thin_walls(V, 1, 0), "min_wall must be"),
    (lambda V: open_thin_walls(V, 1, float('nan')), "min_wall must be"),
    (lambda V: plaster_flow_check(V, V, 1, -1), "plaster_dia must be"),
    (lambda V: plaster_flow_check(V, V[1:], 1, 1), "same shape"),
])
def test_bad_input(call, message):
    with pytest.raises(ValueError, match=message):
        call(np.ones((4, 4, 4), dtype=bool))


def test_without_scipy():
    """The module loads and measures; the other checks name the extra."""
    code = """
import sys
sys.modules['scipy'] = sys.modules['scipy.ndimage'] = None
import numpy as np
from voxelcad import mfg
V = np.ones((4, 4, 4), dtype=bool)
assert mfg.measure_wall_thickness(V, 1.0).max() == 4
assert mfg.pore_stats(~V, V, 1.0)['max'] == 4
for check in (lambda: mfg.open_thin_walls(V, 1.0, 2.0),
              lambda: mfg.plaster_flow_check(V, V, 1.0, 2.0)):
    try:
        check()
    except ImportError as e:
        assert 'pip install scipy' in str(e)
    else:
        raise SystemExit('no error')
"""
    subprocess.run([sys.executable, "-c", code], check=True)


# --- the compiled sweep ---

def both_sweeps(monkeypatch, f, axis, a, shift, edge):
    """The same sweep by the kernel and by NumPy."""
    import voxelcad._kernels as kernels
    fast, slow = f.copy(), f.copy()
    mfg._sweep(fast, axis, a, shift, edge)
    with monkeypatch.context() as m:
        m.setattr(kernels, 'lowest_along_axis', None)
        mfg._sweep(slow, axis, a, shift, edge)
    return fast, slow


@pytest.mark.parametrize('shift', [-1, 0, 1])
def test_the_kernel_gets_the_same_distances_as_numpy(monkeypatch, shift):
    kernels = pytest.importorskip('voxelcad._kernels._fused_parallel')
    assert mfg_kernel() is kernels.lowest_along_axis
    rng = np.random.default_rng(7)
    for case in range(250):
        shape = rng.integers(1, 40, 3) if rng.random() < 0.2 else rng.integers(1, 10, 3)
        if case < 9:            # wider than the lines it takes at once, three times
            shape[case % 3] = 100
        a = int(rng.choice([1, 4, 9, 100, 2**30 // 3]))
        dtype = rng.choice([np.int16, np.int32]) if a <= 9 else np.int64
        most = int(min((n + 1)**2 for n in shape) * a + 3 * a)
        if shift < 0:
            # Balls: minus the squared radius, and 0 where there is none
            f = -rng.integers(0, most + 1, shape) * (rng.random(shape) < 0.3)
            edge = 0
        else:
            f = np.where(rng.random(shape) < rng.random(), most, 0)
            edge = int(rng.choice([0, a, most]))
        fast, slow = both_sweeps(monkeypatch, f.astype(dtype),
                                 int(rng.integers(3)), a, shift, edge)
        if shift < 0:
            fast, slow = np.minimum(fast, 0), np.minimum(slow, 0)
        np.testing.assert_array_equal(fast, slow)


def mfg_kernel():
    import voxelcad._kernels as kernels
    return kernels.lowest_along_axis


def test_without_the_kernel_the_checks_say_the_same(monkeypatch):
    import voxelcad._kernels as kernels
    rng = np.random.default_rng(3)
    V = np.zeros((24, 20, 22), bool)
    for _ in range(9):
        at = rng.integers(0, 14, 3)
        V[tuple(slice(p, p + n) for p, n in zip(at, rng.integers(1, 9, 3)))] = True
    E = np.ones_like(V)

    def answers():
        return (measure_wall_thickness(V, (0.1, 0.12, 0.1)),
                open_thin_walls(V, 0.1, 0.4)[0],
                plaster_flow_check(V, E, 0.1, 0.4, return_map=True)['trapped'],
                np.array(list(pore_stats(V, E, 0.1).values())))
    fast = answers()
    monkeypatch.setattr(kernels, 'lowest_along_axis', None)
    for a, b in zip(fast, answers()):
        np.testing.assert_array_equal(a, b)


def test_a_low_ridge_is_seen_on_the_exact_mesh_only():
    """The guide says so: up to 3 voxels high, the default mesh rounds it."""
    pytest.importorskip("pyvista")
    from voxelcad import Cube
    from voxelcad.mfg import SHAPEWAYS_STERLING_SILVER, lint

    def wall(height, exact):
        plate = Cube([6, 3, 2], voxel_size=0.1)
        line = Cube([4, 0.4, 0.5 + height], voxel_size=0.1)
        part = plate | line.translate([1, 1, 1.5])
        mesh = part.render_surface_mesh(exact=exact)
        return lint(mesh, SHAPEWAYS_STERLING_SILVER)['min wall'].passed

    assert wall(0.3, exact=False) is True
    assert wall(0.4, exact=False) is False
    assert wall(0.1, exact=True) is False


def test_the_voxel_size_has_to_be_the_envelopes_too():
    from voxelcad import Cube
    envelope = Cube(4, center=True, voxel_size=0.1)
    envelope.render_volume()
    solid = np.zeros(envelope._unpack_volume().shape, dtype=bool)
    solid[len(solid)//2] = True
    pore_stats(solid, envelope, 0.1)
    for check in (lambda: pore_stats(solid, envelope, 0.2),
                  lambda: plaster_flow_check(solid, envelope, 0.2, 1.5)):
        with pytest.raises(ValueError, match='is not the voxel size of '
                           'envelope.*array and must have the same'):
            check()


def test_open_pieces_are_counted_alike_wherever_they_lie():
    pv = pytest.importorskip("pyvista")
    from voxelcad.mfg import SHAPEWAYS_STERLING_SILVER, lint

    def open_box(x):
        box = pv.Box((x, x + 2, 0, 2, 0, 2)).triangulate()
        return pv.PolyData(box.points, box.faces.reshape(-1, 4)[1:])
    three = open_box(0) + open_box(5) + open_box(10)
    for x in (0, -5, -20):
        parts = lint(three.translate((x, -7, 3)), SHAPEWAYS_STERLING_SILVER)['parts']
        assert parts.measured == 3 and parts.passed is False


def test_flat_pieces_are_counted_alike_wherever_they_lie():
    """Their volume is 0, and rounding made cavities of some."""
    pv = pytest.importorskip("pyvista")
    from voxelcad.mfg import _count_parts

    def sheet(x):
        return pv.Plane(center=(x, 0, 0), direction=(.3, .4, 1), i_size=1.3,
                        j_size=1.1, i_resolution=3, j_resolution=3).triangulate()
    three = sheet(0) + sheet(5) + sheet(10)
    faces = three.faces.reshape(-1, 4)[:, 1:]
    for place in ((0, 0, 3), (0, -7, 3), (0, 3.3, 3), (-20, 1, 0)):
        moved = np.asarray(three.translate(place, inplace=False).points)
        assert _count_parts(moved, faces) == 3


def test_a_flat_cavity_is_no_part_however_fine_its_mesh():
    """The allowance for rounding grew with the number of triangles."""
    pv = pytest.importorskip("pyvista")
    from voxelcad.mfg import _count_parts

    def box(x, z, level):
        mesh = pv.Box((-x, x, -x, x, -z, z), level=level).triangulate().clean()
        return mesh.points, mesh.faces.reshape(-1, 4)[:, 1:]
    outside, skin = box(12, 2, 1)
    for level in (5, 120):
        slot, faces = box(10, .05, level)
        points = np.vstack([outside, slot])
        assert _count_parts(points, np.vstack(
            [skin, faces[:, ::-1] + len(outside)])) == 1
