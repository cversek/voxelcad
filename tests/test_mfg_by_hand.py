"""Local thickness by its definition: every ball, one after another.  Written
from the docstring of mfg.py alone, by a reader who had not seen the code."""
import itertools

import numpy as np
import pytest

from voxelcad import mfg

ndi = pytest.importorskip("scipy.ndimage")


def _needed(size, centre, h):
    """The squared radius of a ball of this size: half the diameter, and enough
    to be as many voxels wide along each axis."""
    half = [abs(x - round(x)) > .1 for x in centre]
    n = [max(1, int(np.ceil(size / v * (1 - 1e-6)))) for v in h]
    wide = [k + ((k % 2 == 0) != e) for k, e in zip(n, half)]
    off = [(v / 2)**2 if e else 0 for v, e in zip(h, half)]
    return max([(size / 2)**2] + [((w - 1) * v / 2)**2 + sum(off) - o
                                  for w, v, o in zip(wide, h, off)])


def _room(centre, d2, V, h):
    """The squared distance to the nearest empty voxel. Everything outside the
    grid is empty."""
    room = d2[~V].min() if not V.all() else np.inf
    for i, edge in itertools.product(range(3), (-1, None)):
        d = [abs(c - round(c)) * v for c, v in zip(centre, h)]
        d[i] = abs((V.shape[i] if edge is None else edge) - centre[i]) * h[i]
        room = min(room, sum(x * x for x in d))
    return room


def thickness_by_hand(V, h):
    out, box = np.zeros(V.shape), ndi.find_objects(V.astype(int))[0]
    V, h = V[box], np.array(h, float)
    sizes = [s for s in sorted({round(k * v, 9) for v in h
                                for k in range(1, max(V.shape) + 1)})
             if all(np.ceil(s / v * (1 - 1e-6)) <= n
                    for v, n in zip(h, V.shape))]
    at = np.stack(np.meshgrid(*map(np.arange, V.shape), indexing="ij"), -1) * h
    T = np.zeros(V.shape)
    for centre in itertools.product(
            *(np.arange(2 * n - 1) / 2 for n in V.shape)):
        d2 = ((at - np.array(centre) * h)**2).sum(-1)
        room = _room(centre, d2, V, h) - 1e-9
        fits = [s for s in sizes if _needed(s, centre, h) < room]
        if fits:
            T[d2 < room] = np.maximum(T[d2 < room], fits[-1])
    out[box] = np.where(V, T, 0)
    return out


@pytest.mark.parametrize(
    "h", [(1, 1, 1), (1, 1, 2), (1, 1.5, 1), (.7, .7, .7)])
def test_thickness_opening_and_pores_are_what_a_search_by_hand_finds(h):
    rng = np.random.default_rng(5)
    for _ in range(4):
        f = ndi.gaussian_filter(rng.normal(size=rng.integers(5, 10, 3)),
                                rng.uniform(.6, 1.8))
        V = f > np.quantile(f, rng.uniform(.15, .6))
        T = mfg.measure_wall_thickness(V, h)
        np.testing.assert_allclose(T, thickness_by_hand(V, h), atol=1e-4)
        wall = float(rng.choice(np.unique(T[T > 0])))
        opened, _ = mfg.open_thin_walls(V, h, wall)
        np.testing.assert_array_equal(opened, T >= wall * (1 - 1e-6))
        # An envelope that cuts some pores open
        E = f > np.quantile(f, .1)
        S = V & (f > np.quantile(f, .7))
        pores = np.sort(thickness_by_hand(E & ~S, h)[E & ~S])
        want = {"median": pores[int(np.ceil(.5 * len(pores))) - 1],
                "p5": pores[max(0, int(np.ceil(.05 * len(pores))) - 1)],
                "max": pores[-1]}
        assert mfg.pore_stats(S, E, h) == pytest.approx(want, abs=1e-4)
