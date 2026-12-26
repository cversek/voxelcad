"""Every option of export(), with every other one, on every kind of part.

The parts are described a second time here, by formulas of the test's own, and
the files are read by a reader of the test's own.  A new option of
render_surface_mesh(), or a new shape, fails a test below until it has its
place in OPTIONS or PARTS: then it is crossed with all the others.
"""
import inspect
import itertools
import os
import warnings
from functools import cache

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt

import voxelcad
from voxelcad import Cube, Cylinder, GyroidCube, Sphere, VoxelModel, union_all
from voxelcad.gyroid_cube import HyperWigglyGyroidCube, WigglyGyroidCube
from voxelcad.mesh_check import ThinWallWarning
from voxelcad.voxel_grid import VoxelGrid

VS = 0.2


# --- the parts, and what they are -------------------------------------------

def ball(r, at=(0, 0, 0)):
    return lambda p: ((p - at)**2).sum(-1) <= r*r


def box(low, high):
    return lambda p: ((p >= low) & (p <= high)).all(-1)


def rod(r1, r2, h):
    return lambda p: (np.hypot(p[..., 0], p[..., 1]) <= r1 + (r2 - r1)*p[..., 2]/h
                      ) & (p[..., 2] >= 0) & (p[..., 2] <= h)


def moved(part, by):
    return lambda p: part(p - by)


def turned(part, degrees):
    """Around z."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    back = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return lambda p: part(p @ back.T)


def gyroid(lattice, low, high, phi=(0, 0, 0), size=8):
    def part(p):
        x, y, z = np.moveaxis(np.pi*lattice*p + phi, -1, 0)
        F = (np.cos(x)*np.sin(y) + np.cos(y)*np.sin(z) + np.cos(z)*np.sin(x))
        return (low < F) & (F < high) & (np.abs(p) <= size/2).all(-1)
    return part


def by_hand():
    """No shape at all: an array of voxels, a step of two boxes."""
    grid = VoxelGrid((-0.4, 6.4), (-0.4, 6.4), (-0.4, 6.4), VS)
    V = np.zeros(tuple(int(r) for r in grid.res_vector), dtype=bool)
    V[2:32, 2:32, 2:12] = V[2:12, 2:32, 2:32] = True
    return VoxelModel(grid=grid, voxel_data=V)


def read_back():
    mesh = (Cube(6, voxel_size=0.1) - Cylinder(9, r=1.6, voxel_size=0.1)
            .translate([3, 3, -1])).render_surface_mesh()
    return VoxelModel.from_mesh(mesh, voxel_size=VS)


def either(*parts):
    return lambda p: np.any([part(p) for part in parts], axis=0)


#: name: (the part, what it is, its largest piece if it has more than one)
PARTS = {
    'Sphere': (lambda: Sphere(3, voxel_size=VS), ball(3)),
    'Cube': (lambda: Cube([6, 5, 4], voxel_size=VS), box(0, [6, 5, 4])),
    'Cylinder': (lambda: Cylinder(5, r=2.5, voxel_size=VS), rod(2.5, 2.5, 5)),
    'cone': (lambda: Cylinder(5, r1=3, r2=1.2, voxel_size=VS), rod(3, 1.2, 5)),
    'GyroidCube': (
        lambda: GyroidCube(8, lattice_param=0.3, thresh1=-0.6, thresh2=0.6,
                           phi=[1, 0.5, 0], center=True, voxel_size=VS),
        gyroid(0.3, -0.6, 0.6, (1, 0.5, 0))),
    'WigglyGyroidCube': (
        lambda: WigglyGyroidCube(8, lattice_param=0.3, thresh1=-0.6, w_amp=0,
                                 thresh2=0.6, center=True, voxel_size=VS),
        gyroid(0.3, -0.6, 0.6)),
    'HyperWigglyGyroidCube': (
        lambda: HyperWigglyGyroidCube(
            8, lattice_param=0.3, thresh1=-0.6, w_amp=0, thresh2=0.6,
            phi=[0, 2, 0], center=True, voxel_size=VS),
        gyroid(0.3, -0.6, 0.6, (0, 2, 0))),
    'turned': (lambda: Cube(5, voxel_size=VS, center=True).rotate_z(30)
               .translate([10, 0, 0]),
               moved(turned(box(-2.5, 2.5), 30), [10, 0, 0])),
    'scaled': (lambda: Sphere(1.5, voxel_size=VS/2).scale([2, 1.5, 1]),
               lambda p: ball(1.5)(p / [2, 1.5, 1])),
    'drilled': (lambda: Cube(6, voxel_size=VS, center=True) - Cylinder(
        9, r=1.4, center=True, voxel_size=VS),
        lambda p: box(-3, 3)(p) & (np.hypot(p[..., 0], p[..., 1]) > 1.4)),
    'hollow': (lambda: Sphere(3, voxel_size=VS) - Cube(2, voxel_size=VS,
                                                       center=True),
               lambda p: ball(3)(p) & ~box(-1, 1)(p)),
    'cut': (lambda: Sphere(3, voxel_size=VS) & Cube(
        9, voxel_size=VS).translate([0, -4.5, -4.5]),
        lambda p: ball(3)(p) & (p[..., 0] >= 0)),
    'either but not both': (
        lambda: Cube(5, voxel_size=VS) ^ Cube([5, 5, 2], voxel_size=VS)
        .translate([0, 0, 3]), box(0, [5, 5, 3])),
    'the rest of its box': (lambda: ~Sphere(3, voxel_size=VS),
                            lambda p: box(-3, 3)(p) & ~ball(3)(p)),
    'two pieces': (
        lambda: union_all([Sphere(2.5, voxel_size=VS), Cube(
            2, voxel_size=VS).translate([4, 0, 0])]),
        either(ball(2.5), box([4, 0, 0], [6, 2, 2])), ball(2.5)),
    'three sides': (lambda: Cylinder(4, r=2.4, voxel_size=(0.2, 0.1, 0.15)),
                    rod(2.4, 2.4, 4)),
    'array': (by_hand, either(box(0, [6, 6, 2]), box(0, [2, 6, 6]))),
    'mesh': (read_back, lambda p: box(0, 6)(p) & (
        np.hypot(p[..., 0] - 3, p[..., 1] - 3) > 1.6)),
}
SHAPED = [name for name in PARTS if name not in ('array', 'mesh')]

#: Every option but the first, which is left out, so that its default counts.
OPTIONS = {
    'isovalue': [0.2, -0.3],
    'lowpass_cutoff': [0.15, 0],
    'lowpass_order': [2],
    'cache': [False],
    'only_largest_component': [True],
    'target_reduction': [0.8],
    'mc_stride': [1, 3],
    'method': ['cdt'],
    'filter_first': [False],
    'exact': [True],
    'compute_normals': [False],
}


# --- judging a mesh ---------------------------------------------------------

@cache
def probes(name, largest=False):
    """Points on lines along z, and how deep each lies in the part (minus:
    how far outside), by looking at the formula every 0.07 mm."""
    make, *truths = PARTS[name]
    truth = truths[-1 if largest else 0]
    low, high = np.array(make()._own_box()).reshape(2, 3)
    axes = [np.arange(l - 0.7123, h + 0.75, 0.07) for l, h in zip(low, high)]
    p = np.stack(np.meshgrid(*axes, indexing='ij'), -1)
    inside = truth(p)
    depth = 0.07*(distance_transform_edt(inside)
                  - distance_transform_edt(~inside))
    depth -= 0.035*np.sign(depth)       # the surface is halfway to the next
    rng = np.random.default_rng(5)
    i, j = (rng.integers(0, n, 80) for n in depth.shape[:2])
    return p[i, j], depth[i, j]


def turns(points, faces, p):
    """How often the mesh goes round each point, counted along its line."""
    a, b, c = (points[faces[:, i]].astype(float) for i in range(3))
    count = np.zeros(p.shape[:2])
    for i, line in enumerate(p):
        # A hair beside it: on an edge it would meet neither triangle
        x, y = line[0, :2] + (1.3e-5, 2.9e-5)
        def side(u, v):
            return (u[:, 0] - x)*(v[:, 1] - y) - (u[:, 1] - y)*(v[:, 0] - x)
        ab, bc, ca = side(a, b), side(b, c), side(c, a)
        hit = ((ab > 0) & (bc > 0) & (ca > 0)) | ((ab < 0) & (bc < 0) & (ca < 0))
        ab, bc, ca = ab[hit], bc[hit], ca[hit]
        whole = ab + bc + ca
        z = (bc*a[hit, 2] + ca*b[hit, 2] + ab*c[hit, 2]) / whole
        count[i] = (np.sign(whole)*(z > line[:, 2:3])).sum(-1)
    return count


def open_edges(faces):
    """Edges that are not walked as often one way as the other."""
    faces = faces[(faces != np.roll(faces, 1, axis=1)).all(1)].astype(np.int64)
    a, b = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]],
                           faces[:, [2, 0]]]).T
    edge = np.minimum(a, b)*(faces.max() + 1) + np.maximum(a, b)
    return np.count_nonzero(np.bincount(np.unique(edge, return_inverse=True)[1],
                                        np.sign(b - a)))


def read_stl(path):
    raw = path.read_bytes()
    kind = np.dtype([('n', '<f4', 3), ('p', '<f4', (3, 3)), ('rest', '<u2')])
    assert len(raw) == 84 + 50*int(np.frombuffer(raw, '<u4', 1, 80)[0])
    corners = np.frombuffer(raw, kind, offset=84)['p'].reshape(-1, 3)
    points, index = np.unique(corners, axis=0, return_inverse=True)
    return points, index.reshape(-1, 3)


def off_by(name, options, points, faces):
    """How far from where it should be the surface goes, at the probes."""
    p, depth = probes(name, options.get('only_largest_component', False)
                      and len(PARTS[name]) > 2)
    count = turns(points, faces, p)
    odd = ~np.isin(count, (0, 1))
    wrong = (count > 0.5) != (depth > options.get('isovalue', 0))
    return odd.sum(), np.abs(depth - options.get('isovalue', 0))[wrong].max(
        initial=0)


def limit(options):
    """mm.  In samples: four fifths of one, and what each option adds."""
    raw = (options.get('method') == 'cdt' or
           options.get('filter_first') is False)
    coarse = options.get('lowpass_cutoff') == 0.15
    samples = (0.5 if options.get('exact') else 0.8) + 0.3*raw
    samples += (1.05 if raw else 0.35)*coarse
    samples += 0.6*(options.get('isovalue', 0) < 0)     # gaps close
    return 0.07 + samples * VS * options.get('mc_stride', 2)


# --- the tests --------------------------------------------------------------

SINGLE = [{}] + [{name: value} for name, values in OPTIONS.items()
                 for value in values]
PAIRS = [{**a, **b} for a, b in itertools.combinations(SINGLE[1:], 2)
         if set(a) != set(b)]
REFUSED = [set(pair) for pair in (('exact', 'isovalue'),)]


def crossed():
    """Each option on each part; each pair of options on one part in turn, or
    with VOXELCAD_ALL_PAIRS=1 on each (some 1,500 more, three minutes)."""
    names = list(PARTS)
    for name in names:
        for options in SINGLE:
            yield name, options
    for i, options in enumerate(PAIRS):
        for name in (names if os.environ.get('VOXELCAD_ALL_PAIRS')
                     else [names[i % len(names)]]):
            yield name, options


def test_every_option_has_its_place_here():
    given = set(inspect.signature(VoxelModel.render_surface_mesh).parameters)
    assert set(OPTIONS) == given - {'self'} | {'compute_normals'}


def test_every_shape_has_its_place_here():
    shapes, new = set(), [Cube, Cylinder, Sphere]
    while new:
        shapes.update(c.__name__ for c in new)
        new = [d for c in new for d in c.__subclasses__()
               if d.__module__.startswith('voxelcad')]
    shapes.update(name for name, c in vars(voxelcad).items()
                  if inspect.isclass(c) and issubclass(c, VoxelModel))
    assert shapes - {'VoxelModel'} <= set(PARTS)


@pytest.mark.parametrize('name, options', [
    pytest.param(name, options, id=f'{name}-{options}')
    for name, options in crossed()])
def test_the_file_is_the_part(tmp_path, name, options):
    part = PARTS[name][0]()
    refused = (options.get('exact') and name not in SHAPED
               or set(options) in REFUSED)
    if refused:
        with pytest.raises(ValueError, match='exact=True'):
            part.export(tmp_path / 'part.stl', **options)
        return
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        part.export(tmp_path / 'part.stl', **options)
    points, faces = read_stl(tmp_path / 'part.stl')
    assert open_edges(faces) == 0
    turned_oddly, off = off_by(name, options, points, faces)
    assert turned_oddly == 0
    assert off <= limit(options)


def every_step(n):
    """A walk over 0 to n - 1 that takes every step from one to another, and
    stays once on each: a round trip through the graph of all steps."""
    left, walk, here = {i: list(range(n)) for i in range(n)}, [], [0]
    while here:
        if left[here[-1]]:
            here.append(left[here[-1]].pop())
        else:
            walk.append(here.pop())
    return walk[::-1]


@pytest.mark.parametrize('always', [{}, {'target_reduction': 0.5}], ids=str)
@pytest.mark.parametrize('name', ['drilled', 'two pieces', 'array'])
def test_the_export_before_changes_nothing(tmp_path, name, always):
    """The part keeps its voxels, and its last mesh unless that went straight
    to the file, as it does without a reduction.  Each option after each
    other one, on one part: every file is the one a new part gives."""
    ways = [{**always, **options} for options in SINGLE if name in SHAPED
            or not options.get('exact')]
    used, new = PARTS[name][0](), []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', UserWarning)
        for options in ways:
            PARTS[name][0]().export(tmp_path / 'new.stl', **options)
            new.append((tmp_path / 'new.stl').read_bytes())
        before = None
        for way in every_step(len(ways)):
            used.export(tmp_path / 'used.stl', **ways[way])
            assert (tmp_path / 'used.stl').read_bytes() == new[way], (
                before, 'and then', ways[way])
            before = ways[way]


@pytest.mark.parametrize('distance', [0.2, -0.2, -0.6, -1.0])
@pytest.mark.parametrize('size', [(0.1, 0.1, 0.8), (0.05, 0.05, 1.0)], ids=str)
def test_an_offset_goes_the_right_way_along_long_voxels(size, distance):
    """Both samples at a face were cut off at the ends of int8: the top went
    0.12 mm out, whatever was asked."""
    part = Cube([4, 4, 12], voxel_size=size, center=True)
    before = part.render_surface_mesh(mc_stride=2, cache=False).bounds
    after = part.render_surface_mesh(mc_stride=2, cache=False,
                                     isovalue=distance).bounds
    assert after[1] - before[1] == pytest.approx(-distance, abs=0.02)
    assert after[5] - before[5] == pytest.approx(-distance, abs=2*size[2]/8)


def test_the_largest_piece_of_an_offset_part_warns_too():
    """A quarter of the part went without a word."""
    part = (Cube(4, voxel_size=VS) | Cube(3, voxel_size=VS).translate([7, 0, 0])
            | Cube([4, VS, VS], voxel_size=VS).translate([4, 2, 2]))
    for more in ({}, {'isovalue': -0.05}, {'isovalue': 0.05}):
        with pytest.warns(ThinWallWarning, match='left out 27'):
            part.render_surface_mesh(mc_stride=3, cache=False,
                                     only_largest_component=True, **more)
