"""What used to give a wrong part without a word."""
import os
import re
import tracemalloc
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import psutil
import pytest

import voxelcad.environment as ENV
from voxelcad import Cube, Cylinder, GyroidCube, Sphere, _kernels, memory
from voxelcad.gyroid_cube import HyperWigglyGyroidCube, WigglyGyroidCube
from voxelcad.mesh_repair import closure_report
from voxelcad.voxel_grid import VoxelGrid
from voxelcad.voxel_model import VoxelModel

pv = pytest.importorskip("pyvista")

KERNELS = ['compute_sdf_cdt', 'convolve_sdf_spatial', 'fused_scale_convolve',
           'sweep_mc_mesh', 'fused_stl_export', 'fused_mesh_export',
           'collapse_edges']


@pytest.fixture(params=['kernel', 'numpy'])
def path(request, monkeypatch):
    if request.param == 'numpy':
        for name in KERNELS:
            monkeypatch.setattr(_kernels, name, None)
        monkeypatch.setattr(ENV, 'use_cython', False)
    elif not _kernels.CYTHON_AVAILABLE:
        pytest.skip("kernels not compiled")
    return request.param


def test_an_array_that_does_not_fit_its_grid_is_refused():
    cube = Cube(6, voxel_size=0.2, center=True)
    part = cube & cube.translate([20, 0, 0]).translate([-18, 0, 0])
    grid = part.grid
    part.render_volume()
    V = part._unpack_volume()
    with pytest.raises(ValueError, match='does not fit a grid of'):
        VoxelModel(grid=cube.grid, voxel_data=V[1:])
    # The grid of a combined part is known before it is rendered
    same = VoxelModel(grid=grid, voxel_data=V)
    assert same.render_surface_mesh().volume == pytest.approx(4 * 36, rel=0.02)


@pytest.mark.parametrize('dtype', ['uint8', 'int64', 'float32'])
def test_an_array_that_is_not_boolean_is_refused(dtype):
    """uint8 is how packed voxels are kept, so it was read as eight each."""
    grid = VoxelGrid((0, 4), (0, 4), (0, 4), voxel_size=0.5)
    V = np.ones((8, 8, 8), dtype=dtype)
    with pytest.raises(TypeError, match='must be a boolean array'):
        VoxelModel(grid=grid, voxel_data=V)
    assert VoxelModel(grid=grid, voxel_data=V.astype(bool)).voxel_data is not None


@pytest.mark.parametrize('stride', [1, 2])
@pytest.mark.parametrize('method', ['auto', 'cdt'])
def test_cutoff_0_is_no_filter(tmp_path, method, stride):
    if not _kernels.CYTHON_AVAILABLE:
        pytest.skip("kernels not compiled")
    part = Cube(6, voxel_size=0.2, center=True)
    options = dict(method=method, mc_stride=stride, lowpass_cutoff=0)
    mesh = part.render_surface_mesh(cache=False, **options)
    part.export(str(tmp_path / 'part.stl'), **options)
    for made in (mesh, pv.read(tmp_path / 'part.stl')):
        assert closure_report(made)['watertight']
        # An unfiltered cube has cut edges and nothing else amiss
        assert made.volume == pytest.approx(216, rel=0.03 * stride)
    moved = part.render_surface_mesh(cache=False, isovalue=0.5,
                                     mc_stride=stride, lowpass_cutoff=0)
    assert moved.volume == pytest.approx(125, rel=0.05 * stride)


@pytest.mark.parametrize('stride', [1, 2])
@pytest.mark.parametrize('cutoff', [0, 0.25])
def test_a_solid_that_fills_its_grid_is_closed(path, cutoff, stride):
    pytest.importorskip("scipy")
    grid = VoxelGrid((0, 6), (0, 6), (0, 6), voxel_size=0.2)
    full = VoxelModel(grid=grid, voxel_data=np.ones((30, 30, 30), dtype=bool))
    flat = Cube(6, voxel_size=(0.1, 0.2, 0.3), center=True)
    for part in (full, flat):
        mesh = part.render_surface_mesh(method='cdt', mc_stride=stride,
                                        lowpass_cutoff=cutoff, cache=False)
        assert closure_report(mesh)['watertight']
        assert mesh.volume == pytest.approx(216, rel=0.15)
        middle = (3, 3, 3) if part is full else (0, 0, 0)
        assert mesh.center == pytest.approx(middle, abs=0.11 * stride)


@pytest.mark.parametrize('options,error,said', [
    (dict(isovalue=float('nan')), ValueError, 'not nan'),
    (dict(isovalue=float('-inf')), ValueError, 'not -inf'),
    (dict(lowpass_order=-2), ValueError, 'lowpass_order'),
    (dict(lowpass_order=0), ValueError, 'lowpass_order'),
    (dict(lowpass_order=float('nan')), ValueError, 'lowpass_order'),
    (dict(lowpass_cutoff=-0.1), ValueError, 'lowpass_cutoff'),
    (dict(lowpass_cutoff=float('nan')), ValueError, 'lowpass_cutoff'),
    (dict(target_reduction=75), ValueError, 'from 0 to less than 1'),
    (dict(target_reduction=1.0), ValueError, 'from 0 to less than 1'),
    (dict(target_reduction=-0.5), ValueError, 'from 0 to less than 1'),
    (dict(mc_stride=0), ValueError, 'mc_stride'),
    (dict(mc_stride=1.5), ValueError, 'mc_stride'),
    (dict(method='smooth'), ValueError, 'Unknown method'),
    (dict(target_tris=100), TypeError, 'target_tris'),
])
def test_an_option_that_makes_no_sense_is_refused(tmp_path, options, error, said):
    ball = Sphere(r=3, voxel_size=0.3)
    out = tmp_path / 'part.stl'
    with pytest.raises(error, match=said):
        ball.export(str(out), **options)
    assert not out.exists()
    with pytest.raises(error, match=said):
        ball.render_surface_mesh(**options)


@pytest.mark.parametrize('ending', ['stl', '3mf'])
def test_the_error_names_the_call_that_was_made(tmp_path, ending):
    with pytest.raises(TypeError, match=r"^export\(\) has no option 'a', 'b'$"):
        Sphere(1, voxel_size=0.2).export(tmp_path / f'part.{ending}', b=1, a=2,
                                         mc_stride=1)


@pytest.fixture
def shown(monkeypatch):
    """The meshes that would come up in a window, and how."""
    meshes = []
    monkeypatch.setattr(pv.Plotter, 'add_mesh',
                        lambda self, mesh, **how: meshes.append((mesh, how)))
    monkeypatch.setattr(pv.Plotter, 'show', lambda self, **how: None)
    return meshes


def test_plot_shows_the_surface_that_export_writes(shown, tmp_path):
    part = Cube(4, voxel_size=0.3) - Cylinder(9, r=1, voxel_size=0.3)
    options = dict(exact=True, mc_stride=1, lowpass_cutoff=0.3)
    part.plot(mode="surf", show_edges=True, **options)
    part.export(tmp_path / 'part.stl', **options)
    (mesh, how), = shown
    assert mesh.volume == pytest.approx(pv.read(tmp_path / 'part.stl').volume)
    assert mesh.bounds[1] == pytest.approx(4, abs=1e-4)
    assert how['show_edges'] and not set(options) & set(how)


def test_plot_names_an_option_that_it_does_not_have():
    ball = Sphere(1, voxel_size=0.2)
    for mode in 'surf', 'volume':
        with pytest.raises(TypeError, match=r"^plot\(\) has no option 'nope'"):
            ball.plot(mode=mode, nope=1, off_screen=True)
    with pytest.raises(TypeError, match='mode="surf".*\'exact\''):
        ball.plot(exact=True, off_screen=True)
    with pytest.raises(ValueError, match="mode.*'surface'"):
        ball.plot(mode='surface', off_screen=True)


def test_a_difference_keeps_its_volume_through_an_array():
    part = Cube(6, voxel_size=0.2, center=True) - Cylinder(
        h=10, r=1, center=True, voxel_size=0.2)
    part.render_volume()
    again = VoxelModel(grid=part.grid, voxel_data=part._unpack_volume())
    assert again.render_surface_mesh().volume == pytest.approx(
        216 - 6 * np.pi, rel=0.02)


# --- Shapes and transforms ----------------------------------------------------

@pytest.mark.parametrize('make,error,said', [
    # The second number is voxel_size, not a side and not center
    (lambda: Cube(10, True), TypeError, r'voxel_size.*True.*center=True'),
    (lambda: Cube(40, 30, 20), TypeError, r'center.*20.*Cube\(\[40, 30, 20\]\)'),
    (lambda: Cube(4, 2, 1), TypeError, r'center.*1.*Cube\(\[40, 30, 20\]\)'),
    (lambda: Cube(20, 30), ValueError, r'voxel_size=30 is larger.*20 long'),
    (lambda: GyroidCube(10, voxel_size=True), TypeError, 'voxel_size'),
    (lambda: Sphere(3, True), TypeError, 'voxel_size.*True'),
    (lambda: Sphere(3, 7), ValueError, 'larger than the whole part.*6 long'),
    (lambda: Cylinder(10, 2, voxel_size=11), ValueError, '10 long'),
    (lambda: Cylinder(5, 3, center=2), TypeError, 'center.*2'),
    # Sizes
    (lambda: Cube(-4), ValueError, 'size.*above 0.*-4'),
    (lambda: Cube([4, 4, 0]), ValueError, r'size.*\[4, 4, 0\]'),
    (lambda: Cube([4, 4]), ValueError, r'three sides.*\[4, 4\]'),
    (lambda: Cube('4'), TypeError, "size.*'4'"),
    (lambda: Sphere(0), ValueError, 'r must be .*got 0'),
    (lambda: Sphere(float('nan')), ValueError, 'r must be .*nan'),
    (lambda: Sphere([1, 2]), TypeError, 'r must be'),
    (lambda: Cylinder(h=10), ValueError, 'needs a radius'),
    (lambda: Cylinder(h=10, r1=3), ValueError, 'needs a radius.*r2=None'),
    (lambda: Cylinder(h=10, r=3, r1=3), ValueError, 'not both'),
    (lambda: Cylinder(h=-1, r=3), ValueError, 'h must be .*-1'),
    (lambda: Cylinder(h=1, r=-3), ValueError, 'r must be .*-3'),
    (lambda: Cylinder(h=1, r1=-3, r2=1), ValueError, 'r1 must be .*-3'),
    (lambda: Cylinder(h=1, r1=0, r2=0), ValueError, 'larger one of r1 and r2'),
    (lambda: Sphere(3, voxel_size=0), ValueError, 'voxel_size.*got 0'),
    (lambda: Sphere(3, voxel_size=-.2), ValueError, r'voxel_size.*-0\.2'),
    (lambda: Sphere(3, voxel_size=[.1, .2]), ValueError, 'three of them'),
    (lambda: VoxelGrid((0, 1), (0, 1), (0, 1), 0), ValueError, 'voxel_size'),
    (lambda: VoxelGrid((0, 1), (2, 1), (0, 1), 1), ValueError, r'ylim.*\(2, 1\)'),
    # What a gyroid fills
    (lambda: GyroidCube(5, thresh1=.4, thresh2=-.4), ValueError,
     'nothing is between 0.4 and -0.4'),
    (lambda: GyroidCube(5, thresh1=.4, thresh2=.4), ValueError, 'nothing'),
    (lambda: GyroidCube(5, thresh1=-.4), ValueError, 'between 0 and -0.4'),
    (lambda: GyroidCube(5, thresh1=None, thresh2=.4), ValueError, 'thresh1'),
    (lambda: GyroidCube(5, lattice_param=[1, 2]), ValueError, 'lattice_param'),
    # Transforms and booleans
    (lambda: Sphere(3).scale(0), ValueError, 'scale.*other than 0'),
    (lambda: Sphere(3).scale([1, 1, 0]), ValueError, r'\[1\.0, 1\.0, 0\.0\]'),
    (lambda: Sphere(3).scale(True), TypeError, 'scale.*True'),
    (lambda: Sphere(3).translate([1, 2]), ValueError, r'three.*\[1, 2\]'),
    (lambda: Sphere(3).translate(None), TypeError, 'translate.*None'),
    (lambda: Sphere(3).rotate([0, 0, 0], 45), ValueError, 'axis'),
    (lambda: Sphere(3).rotate(45, [0, 0, 1]), ValueError, 'axis.*45'),
    (lambda: Sphere(3).rotate_z('90'), TypeError, "degrees.*'90'"),
    (lambda: Cube(5) - 1, TypeError, r'part - other.*got 1'),
    (lambda: Cube(5) | None, TypeError, r'part \| other.*None'),
    (lambda: Cube(5) & 'x', TypeError, 'part & other'),
    (lambda: Cube(5) ^ 2.0, TypeError, r'part \^ other'),
])
def test_a_shape_that_makes_no_sense_is_refused(make, error, said):
    with pytest.raises(error, match=said):
        make()


def test_what_makes_sense_is_not_refused():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert Cube(np.int64(4), voxel_size=np.float32(0.5)).size.tolist() == [4] * 3
        Cube([4, 2, 1], 0.5, True)
        Cube(4, 0.5, np.bool_(False))
        Sphere(2, voxel_size=(0.5, 0.5, 0.4))
        Cylinder(4, r1=2, r2=0, voxel_size=0.5)
        Cylinder(40, r=0.1, voxel_size=0.5)     # a thin rod in a preview
        GyroidCube(4, thresh1=-0.5, thresh2=0, voxel_size=0.5)
        Sphere(2).scale([-1, 1, 1])


def test_voxels_of_half_the_part_draw_a_warning():
    """Cube(40, 30), meant as a box."""
    with pytest.warns(UserWarning, match=r'voxel_size=30.*Cube\(\[40') as seen:
        Cube(40, 30)
    assert seen[0].filename == __file__


# --- Voxel sizes in a boolean, and memory -------------------------------------

def test_a_forgotten_voxel_size_is_told(monkeypatch):
    monkeypatch.setattr(ENV, 'voxel_size', 0.01)
    plate = Cube(4, voxel_size=0.2)
    hole = Cylinder(h=9, r=1).translate([2, 2, -1])
    with pytest.warns(UserWarning) as seen:
        part = plate - hole
    text = str(seen[0].message)
    assert len(seen) == 1 and seen[0].filename == __file__
    assert 'voxel_size=0.2 and voxel_size=0.01' in text
    assert 'The finer one, 0.01, is used' in text and '8,000 times' in text
    assert 'voxelcad.ENV.voxel_size' in text
    with warnings.catch_warnings():
        warnings.simplefilter('error')      # said once for one mistake
        part - Sphere(1, voxel_size=0.2)
        part.rotate_z(30).scale(2)
        plate | Sphere(1, voxel_size=0.1)
        plate | Sphere(1, voxel_size=0.4)
    with pytest.warns(UserWarning, match='is used for all of it') as seen:
        (plate | plate) & Sphere(1, voxel_size=(0.2, 0.2, 0.09))
    assert 'ENV' not in str(seen[0].message)


@pytest.fixture
def one_megabyte_free(monkeypatch):
    from types import SimpleNamespace
    monkeypatch.setattr(psutil, 'virtual_memory',
                        lambda: SimpleNamespace(available=1e6))
    # A refusal comes before anything is made
    real = np.zeros
    monkeypatch.setattr(np, 'zeros', lambda shape, *a, **k: real(shape, *a, **k)
                        if np.prod(shape, dtype=float) < 1e8
                        else pytest.fail('allocated'))


@pytest.mark.parametrize('numpy_path', [False, True])
def test_a_grid_that_memory_cannot_hold_is_refused(one_megabyte_free,
                                                   monkeypatch, numpy_path):
    if numpy_path:
        monkeypatch.setattr(ENV, 'use_cython', False)
    def parts(size):
        ball = Sphere(5, voxel_size=size)
        yield ball, 1
        yield ball.rotate_z(20), 1
        yield ball - Cube(3, voxel_size=size), 3
        yield VoxelModel, 1
    pv = pytest.importorskip("pyvista")
    for number in range(4):
        def render(size):
            part, arrays = list(parts(size))[number]
            if part is VoxelModel:
                VoxelModel.from_mesh(pv.Sphere(radius=5), voxel_size=size)
            else:
                part.render_volume()
            return arrays
        with pytest.raises(MemoryError) as said:
            render(0.02)
        text = str(said.value)
        count = int(re.search(r'= ([\d,]+) voxels', text).group(1)
                    .replace(',', ''))
        arrays = [1, 1, 3, 1][number]
        need = count * arrays / 8 + (0 if ENV.use_cython else count)
        assert f'{need / 1e9:.4g} GB' in text and '0.001 GB' in text
        assert 'now it is 0.02' in text
        advised = float(re.search(r': ([\d.]+) would fit', text).group(1))
        assert render(advised) == arrays
        with pytest.raises(MemoryError):
            render(advised / 1.4)       # no larger than it has to be


def test_half_of_the_free_memory_is_left_alone(monkeypatch):
    from types import SimpleNamespace
    from voxelcad import voxel_model
    monkeypatch.setattr(ENV, 'use_cython', True)
    grid = VoxelGrid((0, 1), (0, 1), (0, 1), voxel_size=0.01)   # 125000 bytes
    for free, volumes, fits in ((1e6, 1, True), (255e3, 1, True),
                                (245e3, 1, False), (1e6, 4, True),
                                (1e6, 5, False)):
        monkeypatch.setattr(psutil, 'virtual_memory',
                            lambda: SimpleNamespace(available=free))
        if fits:
            voxel_model._check_fits(grid, volumes)
        else:
            with pytest.raises(MemoryError, match='1,000,000 voxels'):
                voxel_model._check_fits(grid, volumes)


@pytest.mark.parametrize('kernel', [True, False])
def test_the_check_counts_what_rendering_takes(monkeypatch, kernel):
    """Measured: what numpy allocates at the worst moment."""
    if kernel and not _kernels.CYTHON_AVAILABLE:
        pytest.skip("kernels not compiled")
    from voxelcad import voxel_model
    monkeypatch.setattr(ENV, 'use_cython', kernel)
    counted, count = [], voxel_model._bytes_needed
    monkeypatch.setattr(voxel_model, '_bytes_needed', lambda *args: (
        counted.append(count(*args)) or counted[-1]))
    size = 0.05
    ball = Sphere(5, voxel_size=size)
    for part in (ball, ball.rotate_x(20), Cylinder(9, r=5, voxel_size=size),
                 GyroidCube(10, voxel_size=size),
                 Sphere(5.1, voxel_size=size) - Cube(10, voxel_size=size)):
        tracemalloc.start()
        part.render_volume()
        taken = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        assert 0.75 < taken/counted.pop() < 1.25


@pytest.mark.skipif(not _kernels.CYTHON_AVAILABLE, reason="needs the kernel")
@pytest.mark.parametrize('ending, options', [
    ('stl', {}), ('stl', dict(mc_stride=3)), ('stl', dict(method='cdt')),
    ('stl', dict(isovalue=0.1)), ('stl', dict(isovalue=0.1, mc_stride=1)),
    ('3mf', {}), ('3mf', dict(mc_stride=1)), ('stl', dict(exact=True))])
@pytest.mark.parametrize('make', [
    lambda size: Sphere(5, voxel_size=size),
    lambda size: Cube([10, 10, 5], voxel_size=size)], ids=['ball', 'box'])
def test_the_check_counts_what_an_export_takes(make, ending, options, tmp_path,
                                               monkeypatch):
    from voxelcad import voxel_model
    make(1).export(tmp_path / f'first.{ending}', **options)     # imports
    part = make(0.04)
    part.render_volume()
    counted = []
    monkeypatch.setattr(
        voxel_model, '_check_fits',
        lambda grid, volumes=1, inside=0, surface=0:
            counted.append(inside + surface))
    tracemalloc.start()
    part.export(tmp_path / f'part.{ending}', **options)
    taken = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Up to 2 MB are the same for any part, and differ between systems
    assert 0.6*(taken - 2e6) < counted[0] < 2.5*taken


def test_an_export_that_memory_cannot_hold_is_refused(monkeypatch, tmp_path):
    """At once: not after the voxels, and not after the samples."""
    monkeypatch.setattr(psutil, 'virtual_memory',
                        lambda: SimpleNamespace(available=12e9))
    monkeypatch.setattr(VoxelModel, 'render_volume',
                        lambda self: pytest.fail('rendered'))
    forgot = Cube([50, 35, 20], voxel_size=0.01)
    monkeypatch.setattr(ENV, 'voxel_size', 0.01)
    with pytest.raises(MemoryError, match='voxel_size.* 0.5, is enough'):
        forgot.export(tmp_path / 'part.stl')
    with pytest.raises(MemoryError, match='would fit'):
        forgot.render_surface_mesh()
    monkeypatch.setattr(ENV, 'voxel_size', 0.1)
    with pytest.raises(MemoryError) as said:
        forgot.export(tmp_path / 'part.stl')
    assert 'without one' not in str(said.value)


def test_a_limit_on_the_process_counts(monkeypatch):
    resource = pytest.importorskip('resource')
    monkeypatch.setattr(psutil, 'virtual_memory',
                        lambda: SimpleNamespace(available=1e15))
    monkeypatch.setattr(memory, '_left_in_container', lambda: None)
    used = psutil.Process().memory_info().vms
    monkeypatch.setattr(resource, 'getrlimit', lambda which: {
        resource.RLIMIT_AS: (used + 10**9, -1)}[which])
    assert memory.free_memory() == pytest.approx(1e9, rel=0.2)
    monkeypatch.setattr(resource, 'getrlimit',
                        lambda which: (resource.RLIM_INFINITY, -1))
    assert memory.free_memory() == 1e15


def test_the_limits_of_a_container_count(tmp_path):
    """The lowest of the group's own and those above it."""
    def group(name, limit, used, unused=0):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        (folder / 'memory.max').write_text(f'{limit}\n')
        (folder / 'memory.current').write_text(f'{used}\n')
        (folder / 'memory.stat').write_text(f'anon 5\ninactive_file {unused}\n')
    own = tmp_path / 'own'
    own.write_text('0::/a/b\n')

    def left():
        return memory._left_in_container(tmp_path, own)
    assert left() is None
    group('a', 'max', 10)
    assert left() is None
    group('a', 1000, 300, 100)
    assert left() == 800
    group('a/b', 500, 100)
    assert left() == 400
    group('', 200, 100)
    assert left() == 100


def test_without_the_kernel_the_check_counts_for_numpy(monkeypatch):
    """Also where use_cython was set to True by hand."""
    from voxelcad import voxel_model
    grid = Sphere(5, voxel_size=1).grid
    monkeypatch.setattr(ENV, 'use_cython', True)
    monkeypatch.setattr(_kernels, 'CYTHON_AVAILABLE', False)
    assert voxel_model._bytes_needed(grid) == 12**3 * 9/8


# --- File names ---------------------------------------------------------------

@pytest.mark.parametrize('ending', ['.stl', '.STL', '.Stl', '.3mf', '.3MF'])
@pytest.mark.parametrize('kind', [str, Path, os.fsencode])
def test_any_path_and_capitals(tmp_path, ending, kind):
    ball = Sphere(3, voxel_size=0.3)
    ball.export(str(tmp_path / f'same{ending.lower()}'), method='cdt')
    ball.export(kind(str(tmp_path / f'part{ending}')), method='cdt')
    ball.export(kind(str(tmp_path / f'small{ending}')), target_reduction=0.5)
    assert ((tmp_path / f'part{ending}').read_bytes()
            == (tmp_path / f'same{ending.lower()}').read_bytes())
    assert (tmp_path / f'small{ending}').stat().st_size > 1000


@pytest.mark.parametrize('name', ['part', 'part.step', 'stl', '.'])
def test_an_unknown_format_names_the_known_ones(tmp_path, name):
    with pytest.raises(ValueError, match=r'\.stl and \.3mf') as said:
        Sphere(3, voxel_size=0.3).export(name)
    assert repr(name) in str(said.value)


# --- An empty part ------------------------------------------------------------

BALL = Sphere(2, voxel_size=0.4)
ROD = Cylinder(h=5, r=0.11, voxel_size=0.4)
ROD.grid = VoxelGrid((-0.4, 0.4), (-0.4, 0.4), (-0.4, 5.6), 0.4)     # between voxels
FAR = BALL.translate([90, 0, 0])


@pytest.mark.parametrize('part,thin', [
    (lambda: BALL - Cube(9, voxel_size=0.4, center=True), None),
    (lambda: BALL & FAR, None),
    (lambda: ~Cube(5, voxel_size=0.4), None),
    (lambda: (BALL & FAR) | (BALL - BALL), None),
    (lambda: (ROD | BALL) - BALL.scale(2), None),
    (lambda: ROD - BALL, 'Cylinder'),
    (lambda: BALL & ROD, 'Cylinder'),
    (lambda: ROD | ROD.translate([0, 0, 1]), 'Cylinder'),
], ids=['cut', 'apart', 'rest', 'nested', 'rod and cut', 'thin - x', 'x & thin',
        'thin | thin'])
def test_an_empty_part_says_whether_it_was_thin_or_cut_away(tmp_path, part, thin):
    with pytest.warns(UserWarning, match='The part is empty') as seen:
        part().export(tmp_path / 'part.stl', method='cdt')
    assert len(seen) == 1 and seen[0].filename == __file__
    text = str(seen[0].message)
    assert ('None of the voxels' in text) == (thin is not None)
    assert ('operations left none' in text) == (thin is None)
    if thin:
        assert f'the {thin} in it' in text and 'try voxel_size=0.1' in text


def test_a_part_that_is_empty_in_the_middle_is_not_called_thin(tmp_path):
    grid = VoxelGrid((0, 160), (0, 160), (0, 160), voxel_size=1)
    V = np.zeros((160, 160, 160), bool)
    V[2, 2, 2] = True
    corner = VoxelModel(grid=grid, voxel_data=V)
    with pytest.warns(UserWarning, match='operations left none'):
        (corner - corner).export(tmp_path / 'part.stl', method='cdt')


def test_a_half_space_is_not_rendered_to_explain_an_empty_part(monkeypatch):
    from voxelcad import voxel_model
    seen = []
    for kind in (Sphere, Cube):
        real = kind._render_cython
        monkeypatch.setattr(kind, '_render_cython', (
            lambda self, grid, M4inv=None, real=real: (
                seen.append(np.prod(grid.res_vector.astype(float))),
                real(self, grid, M4inv))[1]))
    part = BALL & Cube(400, voxel_size=0.4).translate([20, -200, -200])
    with pytest.warns(UserWarning, match='operations left none'):
        voxel_model._warn_empty('x.stl', (part.render_volume(), part)[1])
    assert max(seen) < 200 ** 3


def _sampled(name, n_bytes=512, side=16, stride=1, kernel_side=7):
    """One compiled function that takes a stride, called without the class."""
    kernel = np.zeros((kernel_side,) * 3, dtype=np.int8)
    packed = np.zeros(n_bytes, dtype=np.uint8)
    args = [packed, side, side, side]
    if name != 'compute_sdf_cdt':
        args.append(kernel)
    if name in ('fused_stl_export', 'fused_mesh_export'):
        args += [1.0, 1.0, 1.0]
    if name == 'fused_stl_export':
        args.append(os.devnull)
    return getattr(_kernels, name)(*args, stride=stride)


SAMPLED = ['compute_sdf_cdt', 'fused_scale_convolve', 'fused_stl_export',
           'fused_mesh_export']


# Without the check most of these end the process instead of failing the test
@pytest.mark.skipif(not _kernels.CYTHON_AVAILABLE, reason="no kernels")
@pytest.mark.parametrize('name', SAMPLED)
def test_a_kernel_refuses_what_would_end_the_process(name):
    _sampled(name)
    for stride in (0, -1):
        with pytest.raises(ValueError, match="stride is a whole number"):
            _sampled(name, stride=stride)
    with pytest.raises(ValueError, match="too few for a grid of 16 x 16 x 16"):
        _sampled(name, n_bytes=511)
    if name != 'compute_sdf_cdt':
        with pytest.raises(ValueError, match="kernel is empty"):
            _sampled(name, kernel_side=0)


def test_packed_voxels_of_another_length_are_refused():
    """Moving such a part read past the end of the array, and ended Python."""
    grid = VoxelGrid((0, 4), (0, 4), (0, 4), voxel_size=0.5)
    for n in (0, 63, 65, 512):
        with pytest.raises(ValueError, match='takes 64 bytes, not'):
            VoxelModel(grid=grid, voxel_data=np.zeros(n, dtype=np.uint8))
    with pytest.raises(TypeError, match='must be a boolean array'):
        VoxelModel(grid=grid, voxel_data=np.zeros(64, dtype=np.int64))


@pytest.mark.skipif(not _kernels.CYTHON_AVAILABLE, reason="no kernels")
def test_voxels_put_in_later_are_checked_by_the_kernel():
    part = VoxelModel(grid=VoxelGrid((0, 40), (0, 40), (0, 40), voxel_size=0.1),
                      voxel_data=np.zeros((400,) * 3, dtype=bool))
    part.voxel_data = np.zeros(10, dtype=np.uint8)
    with pytest.raises(ValueError, match='10 packed bytes are too few'):
        part.translate([0.05, 0, 0]).render_volume()


@pytest.mark.skipif(not _kernels.CYTHON_AVAILABLE, reason="no kernels")
def test_a_field_of_another_shape_is_refused(tmp_path):
    packed, kernel = np.zeros(512, np.uint8), np.ones((1, 1, 1), np.int8)
    wrong, right = (np.full((n,) * 3, -1, np.int8) for n in (17, 18))
    name = tmp_path / 'part.stl'
    for kernel_of, end in ((_kernels.fused_mesh_export, []),
                           (_kernels.fused_stl_export, [str(name)])):
        args = [packed, 16, 16, 16, kernel, 1.0, 1.0, 1.0, *end]
        kernel_of(*args, sdf_input=right)
        if end:
            name.unlink()
        with pytest.raises(ValueError, match='sdf_input has the shape'):
            kernel_of(*args, sdf_input=wrong)
    assert not name.exists()


def test_a_mesh_smaller_than_a_voxel_is_refused():
    """A plate of 40 x 30 x 6 mm in metres came in as one voxel."""
    plate = pv.Box((0, 0.04, 0, 0.03, 0, 0.006)).triangulate()
    with pytest.raises(ValueError, match='larger than the whole part.*as mm'):
        VoxelModel.from_mesh(plate, voxel_size=0.1)
    assert VoxelModel.from_mesh(plate, voxel_size=0.002).voxel_data is not None


@pytest.mark.parametrize('kind', [WigglyGyroidCube, HyperWigglyGyroidCube])
def test_the_sharpness_of_waves_is_a_whole_number(kind):
    """2.9 gave the part for 2 without a word."""
    def part(w_expon):
        return kind(2, thresh1=-0.5, thresh2=0.5, w_expon=w_expon,
                    voxel_size=0.2)
    for wrong in (2.9, 0, -3, float('nan')):
        with pytest.raises(ValueError, match='w_expon'):
            part(wrong)
    assert part(3.0).w_expon == 3


def test_a_mesh_of_one_voxel_is_not_refused():
    """In float32 it can be a hair smaller than the voxel."""
    for x in np.linspace(0, 30, 40):
        box = pv.Box(np.repeat([[x, x + 0.1]], 3, axis=0).ravel()).triangulate()
        with pytest.warns(UserWarning, match='more than half'):
            VoxelModel.from_mesh(box, voxel_size=0.1)


def test_a_3mf_file_has_a_unit(tmp_path):
    """The refusal blamed the unit that other files don't have."""
    path = tmp_path / 'a.3mf'
    Cube(1, voxel_size=0.1).export(path)
    with pytest.raises(ValueError, match='larger than the whole part') as told:
        VoxelModel.from_mesh(path, voxel_size=5)
    assert 'no unit' not in str(told.value)
