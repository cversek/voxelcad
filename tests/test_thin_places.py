"""The warning about walls that are there but thin for the sampling."""
import warnings

import numpy as np
import pytest
from scipy import ndimage

from voxelcad import Cube, GyroidCube, Sphere, ThinWallWarning
from voxelcad import _kernels as kernels
from voxelcad import mesh_check
from voxelcad.mesh_check import (THIN_SHARE, THIN_STRIDES, _thin_in_blocks,
                                 thin_stats)


def slanted(thick, shape=(64, 64, 64), way=(1, 2, 3), at=0.1):
    """A wall `thick` voxels wide through the middle, square to `way`."""
    way = np.array(way) / np.linalg.norm(way)
    side = sum(w * (np.arange(n).reshape([-1 if a == b else 1 for b in range(3)])
                  - n / 2)
               for a, (w, n) in enumerate(zip(way, shape)))
    return np.abs(side + at) < thick / 2


def thin_share(V, stride):
    found = thin_stats(np.packbits(V.ravel(order='F')), V.shape, stride)
    return found['thin_voxels'] / V.sum()


def thin_warnings(part, path, **options):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always')
        part.export(path / 'part.stl', **options)
    return [str(w.message) for w in seen
            if issubclass(w.category, ThinWallWarning)
            and 'thin for this sampling' in str(w.message)]


@pytest.mark.skipif(kernels.thin_in_blocks is None, reason="needs the kernel")
def test_the_kernel_counts_as_numpy_does():
    rng = np.random.default_rng(229)
    for turn in range(60):
        shape = tuple(int(n) for n in rng.integers(1, 80, 3))
        stride = int(rng.choice([1, 2, 3, 4, 7, 33, 64]))
        V = ndimage.gaussian_filter(rng.normal(size=shape),
                                    rng.uniform(0, 3)) > 0
        packed = np.packbits(V.ravel(order='F'))
        for threads in (1, 3):
            counted = kernels.thin_in_blocks(packed, *shape, stride,
                                             THIN_STRIDES, threads)
            np.testing.assert_array_equal(
                counted, _thin_in_blocks(packed, shape, stride),
                err_msg=f"{shape}, stride {stride}")


@pytest.mark.skipif(kernels.thin_in_blocks is None, reason="needs the kernel")
def test_the_kernel_counts_the_inside_of_a_thin_wall():
    # Its middle rows are full from end to end, with no surface
    wall = slanted(3, (140, 24, 24), way=(0, 1, 0), at=-2.25)
    packed = np.packbits(wall.ravel(order='F'))
    counted = kernels.thin_in_blocks(packed, *wall.shape, 4, THIN_STRIDES, 1)
    assert counted.sum() == wall.sum()
    np.testing.assert_array_equal(
        counted, _thin_in_blocks(packed, wall.shape, 4))


@pytest.mark.parametrize('stride', [2, 3, 4])
def test_the_limit_is_a_thickness_wherever_the_wall_lies(stride):
    rng = np.random.default_rng(stride)
    for _ in range(12):
        way, at = rng.normal(size=3), rng.uniform(-3, 3)
        assert thin_share(slanted(0.55 * stride, way=way, at=at),
                          stride) > THIN_SHARE
        for thick in (1.0, 1.5, 2.0):
            assert thin_share(slanted(thick * stride, way=way, at=at),
                              stride) < THIN_SHARE
    for along in np.eye(3, dtype=int):
        for at in range(stride):
            # Upright walls have whole voxels
            for thick in (stride, stride + 1, 2 * stride):
                assert thin_share(slanted(thick, way=along, at=at + 0.25),
                                  stride) < THIN_SHARE


def test_a_lattice_that_comes_out_weak_warns_and_a_finer_mesh_does_not(
        tmp_path):
    part = GyroidCube(10, lattice_param=0.2, thresh1=-0.15, thresh2=0.15,
                      voxel_size=0.25)
    message, = thin_warnings(part, tmp_path)
    assert 'Use mc_stride=1' in message and 'most of all around' in message
    assert not thin_warnings(part, tmp_path, mc_stride=1)


def test_the_warning_starts_at_its_share_and_names_the_place(tmp_path,
                                                             monkeypatch):
    part = Cube(16, voxel_size=0.25)
    found = {'thin_block': (2, 0, 1)}
    monkeypatch.setattr(mesh_check, 'thin_stats', lambda *_, **__: found)
    part.render_volume()
    filled = part._unpack_volume().sum()
    found['thin_voxels'] = int(0.99 * THIN_SHARE * filled)
    assert not thin_warnings(part, tmp_path)
    found['thin_voxels'] = int(1.01 * THIN_SHARE * filled)
    message, = thin_warnings(part, tmp_path)
    place = mesh_check._place(part.grid, found['thin_block'], 2)
    assert f"most of all around {place};" in message


def test_a_whole_sampled_field_counts_thin_places_too():
    wall = slanted(1.2)
    packed = np.packbits(wall.ravel(order='F'))
    field = np.where(wall[::2, ::2, ::2], 127, -128)
    counted = mesh_check.field_stats(wall, field, 2)
    thin = thin_stats(packed, wall.shape, 2)
    assert thin['thin_voxels'] > THIN_SHARE * wall.sum()
    assert {k: counted[k] for k in thin} == thin


@pytest.mark.parametrize('part', [
    Cube(8, voxel_size=0.25), Sphere(3, voxel_size=0.25),
    GyroidCube(10, lattice_param=0.2, thresh1=-0.4, thresh2=0.4,
               voxel_size=0.25)], ids=['cube', 'ball', 'lattice'])
def test_sound_parts_say_nothing(part, tmp_path):
    assert not thin_warnings(part, tmp_path)


@pytest.mark.parametrize('kernel', [True, False])
@pytest.mark.parametrize('options', [
    {}, {'exact': True}, {'cache': False}], ids=str)
def test_every_way_to_a_mesh_warns(options, kernel, tmp_path, monkeypatch):
    if not kernel:
        monkeypatch.setattr(kernels, 'thin_in_blocks', None)
    part = GyroidCube(10, lattice_param=0.2, thresh1=-0.15, thresh2=0.15,
                      voxel_size=0.25)
    assert len(thin_warnings(part, tmp_path, **options)) == 1


@pytest.mark.parametrize('options', [
    {'method': 'cdt'}, {'filter_first': False}, {'isovalue': 0.2}], ids=str)
def test_a_part_that_is_mostly_lost_warns_of_that_alone(options, tmp_path):
    part = GyroidCube(10, lattice_param=0.2, thresh1=-0.15, thresh2=0.15,
                      voxel_size=0.25)
    with pytest.warns(ThinWallWarning) as seen:
        part.export(tmp_path / 'part.stl', **options)
    said = [w for w in seen if issubclass(w.category, ThinWallWarning)]
    assert len(said) == 1 and 'thin for this' not in str(said[0].message)


def test_the_place_is_where_the_walls_are():
    V = np.zeros((96, 96, 96), bool)
    V[:40, :40, :40] = True
    wall = slanted(1.2, V.shape, way=(1, 2, 3), at=-40)
    wall[:, :50] = wall[:50] = False
    V |= wall
    found = thin_stats(np.packbits(V.ravel(order='F')), V.shape, 2)
    # In blocks of 16 voxels
    assert min(found['thin_block'][:2]) >= 3
    assert 0.4 * wall.sum() < found['thin_voxels'] <= wall.sum()
