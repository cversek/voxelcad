"""Compiled functions given arrays that are empty, short or of the wrong shape.

Their loops run without checks, so a mistake there doesn't raise: it ends
Python or reads what lies behind an array. All cases run in one child process,
which names each before it tries it. docs/developer/testing-strategy.md says how
to run it with the compiler's address checker, which also sees a stray read that
does no harm.
"""
import os
import subprocess
import sys

import numpy as np
import pytest
import pyvista as pv

from voxelcad import Cube, _kernels as k

pytestmark = pytest.mark.skipif(not k.CYTHON_AVAILABLE,
                                reason="needs the kernel")

M = np.eye(4)
KERNEL = np.ones((7, 7, 7), np.int8)
POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
FACES = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
SHAPES = {
    'cube': (0, 0, 0, 1, 1, 1),
    'sphere': (0, 0, 0, 1),
    'cylinder': (0, 0, 0, 2, 1, 0),
    'gyroid': (0,) * 3 + (1,) * 6 + (0,) * 4 + (1, 0, 0),
    'wiggly_gyroid': (0,) * 3 + (1,) * 6 + (0,) * 4 + (1, 0, 2, 0.1, 3),
    'hyperwiggly_gyroid': (0,) * 3 + (1,) * 6 + (0,) * 4 + (1, 0, 2, 0.1, 3),
}
GRIDS = ((0, 0, 0), (0, 5, 5), (5, 5, 0), (1, 1, 1), (1, 9, 9), (9, 1, 9),
         (9, 9, 1), (2, 2, 2), (3, 17, 5))
SMALL = (2, 3, 4)


def axis(n):
    return np.arange(n, dtype=float)


def full(shape):
    return np.full((int(np.prod(shape)) + 7) // 8, 255, np.uint8)


def field(*shape):
    return np.random.default_rng(0).integers(-9, 9, shape).astype(np.int8)


def shape_kernel(name, grid, *matrix):
    return getattr(k, 'evaluate_and_pack_' + name)(
        *map(axis, grid), *SHAPES[name], *matrix)


def resample(source, packed, grid, *matrix, axes=None):
    return k.resample_and_pack(*map(axis, axes or source), packed, *source,
                               *map(axis, grid), *matrix)


def export(name, packed, grid, **options):
    where = [os.devnull] if name == 'fused_stl_export' else []
    return getattr(k, name)(packed, *grid, options.pop('kernel', KERNEL),
                            1., 1., 1., *where, **options)


def lowest(shape, along):
    f = np.ones(shape, np.int32)
    k.lowest_along_axis(f, along, 4, 0, 0)
    return f


# May raise a ValueError, and may not do more harm than that
ODD = {}
for g in GRIDS:
    for name in SHAPES:
        ODD[f'{name} {g}'] = lambda g=g, n=name: shape_kernel(n, g)
        ODD[f'{name} {g} turned'] = lambda g=g, n=name: shape_kernel(n, g, M)
    ODD[f'resample to {g}'] = lambda g=g: resample(SMALL, full(SMALL), g)
    ODD[f'resample from {g}'] = lambda g=g: resample(g, full(g), SMALL, M)
    ODD[f'convolve {g}'] = lambda g=g: k.convolve_sdf_spatial(field(*g), KERNEL)
    for stride in (1, 2, 50):
        ODD[f'distances {g} {stride}'] = (
            lambda g=g, s=stride: k.compute_sdf_cdt(full(g), *g, s))
        for first in (False, True):
            ODD[f'smooth {g} {stride} {first}'] = (
                lambda g=g, s=stride, f=first: k.fused_scale_convolve(
                    full(g), *g, KERNEL, s, filter_first=f))
        for name in ('fused_stl_export', 'fused_mesh_export'):
            for stats in (None, {}):
                ODD[f'{name} {g} {stride} {stats}'] = (
                    lambda g=g, s=stride, n=name, t=stats: export(
                        n, full(g), g, stride=s, stats=None if t is None else {}))
    if min(g):
        ODD[f'marching cubes {g}'] = (
            lambda g=g: k.sweep_mc_mesh(field(*g), 1., 1., 1.))
        ODD[f'thin {g}'] = lambda g=g: [
            k.thin_in_blocks(full(g), *g, s, 0.8) for s in (1, 3, 64)]
        ODD[f'labels {g}'] = lambda g=g: k.connected_labels(
            full(g), *g, [np.subtract(g, 1), (0, 0, 0)])
    for along in range(3):
        ODD[f'lowest {g} {along}'] = lambda g=g, a=along: lowest(g, a)
ODD['convolve without a kernel'] = lambda: k.convolve_sdf_spatial(
    field(9, 9, 9), np.zeros((0, 0, 0), np.int8))
ODD['voxels of no size'] = lambda: k.sweep_mc_mesh(field(9, 9, 9), np.nan, 0, 1)
ODD['collapse nothing'] = lambda: k.collapse_edges(
    np.zeros((0, 3)), np.zeros((0, 3), int), 2)
ODD['collapse to less than nothing'] = lambda: k.collapse_edges(
    POINTS, FACES, -5)

# Has to be refused
WRONG = {
    **{f'{name}, matrix {m}': (lambda n=name, m=m: shape_kernel(
        n, SMALL, np.zeros(m)))
       for name in SHAPES for m in ((2, 2), (3, 3), (0, 4))},
    'resample, matrix': lambda: resample(SMALL, full(SMALL), SMALL,
                                         np.zeros((2, 4))),
    'resample, short': lambda: resample(SMALL, full(SMALL)[:1], SMALL),
    'resample, no coordinates': lambda: resample(SMALL, full(SMALL), SMALL,
                                                 axes=(0, 0, 0)),
    'distances, short': lambda: k.compute_sdf_cdt(full(SMALL)[:1], *SMALL, 1),
    'distances, stride 0': lambda: k.compute_sdf_cdt(full(SMALL), *SMALL, 0),
    'smooth, short': lambda: k.fused_scale_convolve(full(SMALL)[:1], *SMALL,
                                                    KERNEL),
    **{f'{name}, {what}': (lambda n=name, o=options: export(
        n, o.pop('packed', full((64,) * 3)), (64,) * 3, **o))
       for name in ('fused_stl_export', 'fused_mesh_export')
       for what, options in (
           ('short', {'packed': full(SMALL)}), ('stride 0', {'stride': 0}),
           ('no kernel', {'kernel': np.zeros((0, 0, 0), np.int8)}),
           ('other field', {'sdf_input': field(3, 3, 3)}),
           ('other field, stats', {'sdf_input': field(3, 3, 3), 'stats': {}}))},
    'thin, short': lambda: k.thin_in_blocks(full(SMALL)[:1], *SMALL, 2, 0.8),
    'thin, stride 0': lambda: k.thin_in_blocks(full(SMALL), *SMALL, 0, 0.8),
    'thin, stride 65': lambda: k.thin_in_blocks(full(SMALL), *SMALL, 65,
                                                0.8),
    'labels, short': lambda: k.connected_labels(full(SMALL)[:1], *SMALL,
                                                [(0, 0, 0)]),
    'labels, outside': lambda: k.connected_labels(full(SMALL), *SMALL,
                                                  [(0, 90000, 0)]),
    'labels, negative': lambda: k.connected_labels(full(SMALL), *SMALL,
                                                   [(0, -90000, 0)]),
    'collapse, too high': lambda: k.collapse_edges(POINTS, FACES + 10**7, 2),
    'collapse, negative': lambda: k.collapse_edges(POINTS, FACES - 10**7, 2),
    'collapse, held short': lambda: k.collapse_edges(
        POINTS, FACES, 2, held=np.zeros(1, bool)),
}


def test_no_odd_input_ends_python():
    run = subprocess.run([sys.executable, __file__], capture_output=True,
                         text=True, timeout=600)
    last = run.stdout.splitlines()[-1:]
    assert run.returncode == 0, f"{last}\n{run.stderr[-2000:]}"
    assert last == ['all tried']


@pytest.mark.skipif(not os.environ.get('VOXELCAD_BIG'),
                    reason="VOXELCAD_BIG=1; takes up to 10 GB and minutes")
class TestPastTwoBillion:
    """32-bit indices wrapped around, and Python crashed."""

    def test_distances(self):
        n = 1300
        packed = np.zeros((n**3 + 7) // 8, np.uint8)
        x, y, z = np.indices((10, 10, 10)).reshape(3, -1) + n - 30
        bit = x + n * (y + n * z)
        np.bitwise_or.at(packed, bit >> 3, (128 >> (bit & 7)).astype(np.uint8))
        d = k.compute_sdf_cdt(packed, n, n, n, 1)
        block = d[(slice(n - 29, n - 19),) * 3]
        assert (block.min(), block.max()) == (1, 5)
        assert d[n - 30, n - 25, n - 25] == -1

    def test_a_single_layer(self):
        """Its rows were counted in 32 bits as well."""
        n = 46400
        x = np.arange(n, dtype=float)
        layer = k.evaluate_and_pack_cube(x, x, axis(1), n - 1., n - 1., 0.,
                                         2.5, 2.5, 1.)
        filled = np.flatnonzero(layer)
        bits = np.unpackbits(layer[filled]).reshape(-1, 8)
        at = (filled[:, None] * 8 + np.arange(8))[bits == 1]
        want = np.arange(n - 3, n) + n * np.arange(n - 3, n)[:, None]
        assert np.array_equal(at, want.ravel())

    def test_default_export(self, tmp_path):
        """More than two billion samples, of every second voxel each way."""
        part = Cube([2, 3, 4], voxel_size=0.1)
        part = part | part.translate([260, 260, 260])
        part.export(tmp_path / 'a.stl')
        mesh = pv.read(tmp_path / 'a.stl')
        assert mesh.n_open_edges == 0
        assert mesh.volume == pytest.approx(48, rel=0.01)
        assert mesh.bounds == pytest.approx((0, 262, 0, 263, 0, 264), abs=0.05)


if __name__ == '__main__':
    for name, call in ODD.items():
        print(name, flush=True)
        try:
            call()
        except ValueError:
            pass
    for name, call in WRONG.items():
        print(name, flush=True)
        try:
            call()
        except ValueError:
            continue
        sys.exit('was not refused')
    print('all tried')
