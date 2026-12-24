"""Test same-grid boolean fast path.

IMPORTANT: Same-grid requires identical bounding boxes.
Cube(size=10, center=True) and GyroidCube(size=10, center=True) both have
bbox [-5,5]^3. Do NOT use Cube+Sphere (different bboxes — Phase 10.1 scope).
"""
import numpy as np
import pytest
from voxelcad import Cube, GyroidCube
from tests.conftest import LOW_RES_VS


def _make_pair():
    """Two primitives with identical grids."""
    a = Cube(size=10, voxel_size=LOW_RES_VS, center=True)
    b = GyroidCube(size=10, voxel_size=LOW_RES_VS, center=True)
    a.render_volume()
    b.render_volume()
    return a, b


def test_union_fast_path():
    a, b = _make_pair()
    result = a | b
    assert result.voxel_data is not None, "combined at once"
    assert result.voxel_data.dtype == np.uint8


def test_intersection_fast_path():
    a, b = _make_pair()
    result = a & b
    assert result.voxel_data is not None
    assert result.voxel_data.sum() > 0


def test_xor_fast_path():
    a, b = _make_pair()
    result = a ^ b
    assert result.voxel_data is not None
    # XOR of cube (all True) and gyroid (partial) should have voxels
    assert result.voxel_data.sum() > 0


def test_difference_fast_path():
    a, b = _make_pair()
    result = a - b
    assert result.voxel_data is not None
    assert result.voxel_data.sum() > 0


def test_invert():
    a, _ = _make_pair()
    inv = ~a
    assert inv.voxel_data is not None
    # Double invert should recover original packed bytes
    double_inv = ~inv
    assert np.array_equal(double_inv.voxel_data, a.voxel_data)


@pytest.mark.parametrize('at', [0, 50_000, 200_000])
def test_rendered_parts_beside_each_other_are_not_on_one_grid(at):
    """Their arrays have one shape.  Far out a voxel is little beside the
    coordinates, and a - b came out empty."""
    a = Cube(4, voxel_size=0.3).translate([at, 0, 0])
    b = Cube(4, voxel_size=0.3).translate([at + 0.6, 0, 0])
    for part in (a, b):
        part.render_volume()
    filled = {}
    for name, part in (('or', a | b), ('sub', b - a), ('and', a & b)):
        part.render_volume()
        filled[name] = np.count_nonzero(part._unpack_volume())
    one = np.count_nonzero(a._unpack_volume())
    assert filled['or'] == one + filled['sub'] == 2 * one - filled['and']
    assert 0.1 < filled['sub'] / one < 0.2

