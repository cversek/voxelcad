"""OMP_NUM_THREADS and OMP_THREAD_LIMIT bound the threads, and the number of
threads changes no result."""
import os
import subprocess
import sys
import time

import numpy as np
import pytest
import scipy.spatial

import voxelcad._kernels as kernels
from voxelcad import Cube, Cylinder, GyroidCube, Sphere, ThinWallWarning
from voxelcad.gyroid_cube import HyperWigglyGyroidCube, WigglyGyroidCube
from voxelcad.mfg import measure_wall_thickness
from voxelcad.threads import thread_limit
from voxelcad.voxel_model import VoxelModel

pytestmark = pytest.mark.skipif(not kernels.CYTHON_AVAILABLE,
                                reason="needs the kernel")


@pytest.fixture
def allow(monkeypatch):
    def allow(threads=None, limit=None):
        for name, value in (('OMP_NUM_THREADS', threads),
                            ('OMP_THREAD_LIMIT', limit)):
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, str(value))
    return allow


@pytest.mark.parametrize('threads, limit, both', [
    (None, None, None), (4, None, 4), (None, 4, 4), (4, 2, 2), (2, 4, 2),
    ('6,2', None, 6), (' 3 ', None, 3), ('many', 0, None)])
def test_the_lower_limit_counts(threads, limit, both, allow):
    allow(threads, limit)
    assert thread_limit() == both


def test_without_a_limit_all_cores_are_used(allow):
    allow()
    cores = kernels._detect_p_cores()
    assert kernels._get_optimal_threads(1000) == cores
    assert kernels._get_optimal_threads(1) == 1


def test_a_number_given_to_a_kernel_is_bounded_too(allow):
    allow()
    assert kernels._get_optimal_threads(1000, 50) == 50
    allow(3)
    assert kernels._get_optimal_threads(1000, 50) == 3
    assert kernels._get_optimal_threads(1000, 2) == 2


@pytest.mark.parametrize('limit', range(1, 10))
@pytest.mark.parametrize('asked', [(0, 0), (20, 7)])
def test_smoothing_and_marching_cubes_share_the_limit(limit, asked, allow):
    """They run side by side, or in turns on one thread."""
    allow(limit)
    smooth, cubes, turns = kernels._fused_parallel._share_export_threads(
        *asked, 100, 100)
    assert min(smooth, cubes) >= 1
    assert turns == (limit == 1)
    assert turns or smooth + cubes <= limit


def _results(folder):
    """What the kernels make of parts whose slices don't end with a byte."""
    size, v = [4, 3.1, 3.3], 0.1
    walls = dict(thresh1=-0.5, thresh2=0.5, voxel_size=v)
    parts = [Cube(size, voxel_size=v), Sphere(1.7, voxel_size=v),
             Cylinder(3, r1=1, r2=1.7, voxel_size=v), GyroidCube(size, **walls),
             WigglyGyroidCube(size, **walls),
             HyperWigglyGyroidCube(size, **walls)]
    parts += [part.rotate([1, 2, 3], 25) for part in parts]
    for part in parts:
        part.render_volume()
    parts.append(VoxelModel(grid=parts[-1].grid,
                            voxel_data=parts[-1]._unpack_volume()).rotate_x(40))
    parts[-1].render_volume()
    assert any(np.prod(part.grid.res_vector[:2]) % 8 for part in parts)
    results = [part.voxel_data for part in parts]
    lattice = parts[3]
    for options in (dict(), dict(mc_stride=1), dict(method='cdt'),
                    dict(filter_first=False)):
        lattice.export(folder / 'part.stl', **options)
        results.append(np.fromfile(folder / 'part.stl', dtype=np.uint8))
        mesh = lattice.render_surface_mesh(cache=False, **options)
        results += [np.asarray(mesh.points), np.asarray(mesh.faces)]
    results.append(np.asarray(lattice.render_surface_mesh(
        cache=False, isovalue=0.05).points))
    results.append(measure_wall_thickness(lattice, None))
    # What is lost in the export is counted along with it
    thin = (Cube(2.3, voxel_size=v)
            | Cube([0.1, 2, 2], voxel_size=v).translate([3, 0, 0.1]))
    with pytest.warns(ThinWallWarning) as said:
        thin.export(folder / 'part.stl')
        thin.render_surface_mesh(mc_stride=2)
    results += [np.array(str(warning.message)) for warning in said]
    return results


@pytest.mark.filterwarnings('ignore')
def test_the_number_of_threads_changes_nothing(allow, tmp_path):
    allow(1)
    one = _results(tmp_path)
    for threads in (3, 8):
        allow(threads)
        several = _results(tmp_path)
        assert len(several) == len(one)
        for alone, together in zip(one, several):
            np.testing.assert_array_equal(alone, together)


@pytest.mark.parametrize('threads, workers', [(3, 3), (None, -1)])
def test_the_search_of_an_offset_keeps_to_it(threads, workers, allow,
                                             monkeypatch):
    seen = []

    class Tree(scipy.spatial.cKDTree):
        def query(self, *args, **kwargs):
            seen.append(kwargs['workers'])
            return super().query(*args, **kwargs)

    monkeypatch.setattr(scipy.spatial, 'cKDTree', Tree)
    allow(threads)
    Sphere(1, voxel_size=0.1).render_surface_mesh(isovalue=0.1)
    assert seen == [workers]


def test_no_two_threads_write_to_one_byte(allow):
    """Slices of nine voxels: nearly each byte belongs to two of them."""
    allow()
    three, many = np.arange(3.0), np.arange(41.0)
    args = three, three, many, 0, 0, 0, 99, 99, 99
    full = kernels.evaluate_and_pack_cube(*args, n_threads=1)
    assert np.unpackbits(full).sum() == 9*41
    for _ in range(4000):
        np.testing.assert_array_equal(
            kernels.evaluate_and_pack_cube(*args, n_threads=8), full)


CHILD = """
import sys, voxelcad
print('ready', flush=True)
sys.stdin.readline()
part = voxelcad.GyroidCube(10, voxel_size=0.03)
part.render_volume()
part.export(sys.argv[1])
"""


def _running(pid):
    """Threads of a process that run or wait for a core, at this moment."""
    count = 0
    for task in os.listdir(f'/proc/{pid}/task'):
        try:
            with open(f'/proc/{pid}/task/{task}/stat') as f:
                count += f.read().rsplit(')', 1)[1].split()[0] == 'R'
        except OSError:                 # it has just ended
            pass
    return count


@pytest.mark.skipif(not os.path.exists('/proc/self/task'),
                    reason="looks at threads in /proc")
@pytest.mark.skipif((os.cpu_count() or 1) < 8, reason="needs cores to limit")
@pytest.mark.parametrize('limit', [1, 3])
def test_no_more_threads_run(limit, tmp_path):
    env = dict(os.environ, OMP_NUM_THREADS=str(limit),
               PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    seen = []
    with subprocess.Popen([sys.executable, '-c', CHILD, tmp_path / 'a.stl'],
                          env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as child:
        child.stdout.readline()
        child.stdin.write(b'\n')
        child.stdin.close()
        while child.poll() is None:
            try:
                seen.append(_running(child.pid))
            except FileNotFoundError:
                break
            time.sleep(0.0005)
    assert child.returncode == 0
    # A thread that OpenMP sends home can be seen on its way out
    assert np.mean(np.array(seen) > limit) < 0.05
    assert max(seen) >= limit
