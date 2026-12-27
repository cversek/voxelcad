"""Tests for CSG Tree Query Planner (Phase 10.5 — Unified Interface).

Validates that _plan_execution() correctly:
1. Collects all leaves in tree traversal order
2. Records operations in postfix order
3. Computes common (union) grid for all leaves
4. All leaves render on common grid via render_on_grid()
"""
import pytest
import numpy as np

from voxelcad.sphere import Sphere
from voxelcad.cube import Cube
from voxelcad.cylinder import Cylinder
from voxelcad.gyroid_cube import GyroidCube
from voxelcad.voxel_model import (
    VoxelModel, CSGModel, TransformedModel,
    LeafNode, ExecutionPlan,
)
import voxelcad.environment as ENV


# Use coarse voxel size for fast tests
VS = 1.0


class TestUnifiedInterface:
    """Test that all primitives implement _render_cython/_render_numpy."""

    def test_all_primitives_have_render_methods(self):
        """All primitives override _render_cython and _render_numpy."""
        primitives = [
            Sphere(r=5, voxel_size=VS),
            Cube(size=10, voxel_size=VS),
            Cylinder(h=10, r=5, voxel_size=VS),
            GyroidCube(size=10, voxel_size=VS, thresh1=0.5),
        ]
        for p in primitives:
            assert hasattr(p, '_render_cython'), f"{type(p).__name__} missing _render_cython"
            assert hasattr(p, '_render_numpy'), f"{type(p).__name__} missing _render_numpy"
            assert hasattr(p, 'render_on_grid'), f"{type(p).__name__} missing render_on_grid"

    def test_render_on_grid_returns_packed_array(self):
        """render_on_grid returns packed uint8 array."""
        s = Sphere(r=5, voxel_size=VS)
        result = s.render_on_grid(s.grid)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.uint8

    def test_render_on_grid_same_grid_shortcut(self):
        """After render_volume(), render_on_grid(own grid) returns cached data."""
        s = Sphere(r=5, voxel_size=VS)
        s.render_volume()  # populates voxel_data
        data1 = s.render_on_grid(s.grid)
        data2 = s.render_on_grid(s.grid)
        assert data1 is data2  # same object via same-grid shortcut

    def test_numpy_fallback_produces_result(self):
        """_render_numpy produces non-empty result for all primitives."""
        primitives = [
            Sphere(r=5, voxel_size=VS),
            Cube(size=10, voxel_size=VS),
            Cylinder(h=10, r=5, voxel_size=VS),
            GyroidCube(size=10, voxel_size=VS, thresh1=0.5),
        ]
        for p in primitives:
            result = p._render_numpy(p.grid)
            assert isinstance(result, np.ndarray)
            assert result.dtype == np.uint8
            assert np.unpackbits(result, bitorder='big').sum() > 0, f"{type(p).__name__} produced empty result"

    def test_render_on_grid_with_foreign_grid(self):
        """Primitive can render on a different (foreign) grid."""
        s = Sphere(r=3, voxel_size=VS)
        # Foreign grid: larger, different origin
        from voxelcad.voxel_grid import VoxelGrid
        foreign = VoxelGrid(xlim=(-5, 5), ylim=(-5, 5), zlim=(-5, 5), voxel_size=VS)
        result = s.render_on_grid(foreign)
        assert isinstance(result, np.ndarray)
        assert np.unpackbits(result, bitorder='big').sum() > 0


class TestQueryPlannerTreeWalk:
    """Test _plan_execution() tree walking and leaf collection."""

    def test_simple_binary_csg(self):
        """Simple A & B produces 2 leaves and 1 operation."""
        a = Sphere(r=5, voxel_size=VS)
        b = Cube(size=8, voxel_size=VS * 2)
        csg = a & b
        assert isinstance(csg, CSGModel)

        plan = csg._plan_execution()
        assert len(plan.leaves) == 2
        assert len(plan.operations) == 1
        assert plan.operations[0][0] == 'and'

    def test_depth_2_csg_tree(self):
        """(A | B) & C produces 3 leaves and 2 operations."""
        a = Sphere(r=5, voxel_size=VS)
        b = Cube(size=8, voxel_size=VS * 2)
        c = Cylinder(h=10, r=4, voxel_size=VS * 3)
        csg = (a | b) & c
        assert isinstance(csg, CSGModel)

        plan = csg._plan_execution()
        assert len(plan.leaves) == 3
        assert len(plan.operations) == 2
        assert plan.operations[0][0] == 'or'
        assert plan.operations[1][0] == 'and'

    def test_depth_3_csg_tree(self):
        """((A & B) | (C & D)) produces 4 leaves and 3 operations."""
        a = Sphere(r=5, voxel_size=VS)
        b = Cube(size=8, voxel_size=VS * 2)
        c = Cylinder(h=10, r=4, voxel_size=VS * 3)
        d = Sphere(r=3, voxel_size=VS * 4)
        csg = (a & b) | (c & d)
        assert isinstance(csg, CSGModel)

        plan = csg._plan_execution()
        assert len(plan.leaves) == 4
        assert len(plan.operations) == 3

    def test_common_grid_is_what_the_result_can_fill(self):
        """The box around both for a union, less for the others."""
        a = Sphere(r=5, voxel_size=0.2)
        b = Cube(size=20, voxel_size=0.2)
        room = 12 * 0.2         # four voxels, and up to a multiple of eight
        for csg, low, high in ((a | b, -5, 20), (a ^ b, -5, 20), (a & b, 0, 5),
                               (a - b, -5, 5), (b - a, 0, 20)):
            grid = csg._plan_execution().common_grid
            assert grid is csg.grid
            for lim in (grid.xlim, grid.ylim, grid.zlim):
                assert low - room <= lim[0] < low
                assert high < lim[1] <= high + room


class TestExecutionPlanRepr:
    """Test ExecutionPlan string representation."""

    def test_repr_includes_key_info(self):
        """ExecutionPlan repr shows leaves and common_grid status."""
        a = Sphere(r=5, voxel_size=VS)
        b = Cube(size=8, voxel_size=VS * 2)
        csg = a & b
        assert isinstance(csg, CSGModel)

        plan = csg._plan_execution()
        r = repr(plan)
        assert "leaves=2" in r
        assert "common_grid=" in r


class TestCSGRenderVolume:
    """Test CSGModel.render_volume() with unified interface."""

    def test_csg_render_produces_volume(self):
        """CSGModel renders all leaves on common grid."""
        a = Sphere(r=5, voxel_size=VS * 2)
        b = Cube(size=8, voxel_size=VS * 2)
        csg = a & b
        if isinstance(csg, CSGModel):
            csg.render_volume()
            assert csg.voxel_data is not None
            assert csg.grid is not None

    def test_csg_incompatible_grids_renders(self):
        """CSGModel with different voxel_size leaves still renders."""
        a = Sphere(r=5, voxel_size=VS)
        b = Cube(size=8, voxel_size=VS * 2)
        csg = a & b
        assert isinstance(csg, CSGModel)
        csg.render_volume()
        assert csg.voxel_data is not None

    def test_csg_correct_intersection(self):
        """Planned execution produces geometrically correct results."""
        s = Sphere(r=3, voxel_size=VS * 2)
        c = Cube(size=10, center=True, voxel_size=VS * 2)
        csg = s & c
        if isinstance(csg, CSGModel):
            csg.render_volume()
            s_alone = Sphere(r=3, voxel_size=VS * 2)
            s_alone.render_volume()
            csg_sum = np.unpackbits(csg.voxel_data, bitorder='big').sum()
            s_sum = np.unpackbits(s_alone.voxel_data, bitorder='big').sum()
            assert abs(csg_sum - s_sum) / max(s_sum, 1) < 0.1

    def test_depth_2_csg_renders(self):
        """(A | B) & C renders correctly."""
        a = Sphere(r=3, voxel_size=VS * 2)
        b = Cube(size=6, center=True, voxel_size=VS * 2)
        c = Cylinder(h=10, r=5, center=True, voxel_size=VS * 2)
        csg = (a | b) & c
        if isinstance(csg, CSGModel):
            csg.render_volume()
            assert csg.voxel_data is not None
            assert np.unpackbits(csg.voxel_data, bitorder='big').sum() > 0

    def test_idempotent_render(self):
        """Calling render_volume() twice returns same data."""
        a = Sphere(r=5, voxel_size=VS * 2)
        b = Cube(size=8, voxel_size=VS * 2)
        csg = a & b
        if isinstance(csg, CSGModel):
            data1 = csg.render_volume()
            data2 = csg.render_volume()
            assert data1 is data2

    def test_transformed_in_csg(self):
        """Transformed primitive in CSG renders via render_on_grid(grid, M4inv)."""
        s = Sphere(r=5, voxel_size=VS * 2)
        t = s.rotate_z(45)
        b = Cube(size=8, voxel_size=VS * 2)
        csg = t & b
        if isinstance(csg, CSGModel):
            csg.render_volume()
            assert csg.voxel_data is not None
            assert np.unpackbits(csg.voxel_data, bitorder='big').sum() > 0


def test_a_shape_gets_a_grid_that_fits():
    """A standing cylinder had one twice as wide, and four times the voxels."""
    vs = 0.5
    ball = Sphere(5, voxel_size=vs)
    for rod in (Cylinder(10, r=5, voxel_size=vs),
                Cylinder(10, r=5, center=True, voxel_size=vs)):
        np.testing.assert_array_equal(rod.grid.res_vector, ball.grid.res_vector)


@pytest.mark.parametrize('by', [0.5, 0.3, 2, [0.5, 1, 3]], ids=str)
def test_a_scaled_shape_is_as_if_made_so(by):
    """Its faces lay on the middles of voxels: scaled to a half, a box came out
    a voxel larger than one made in that size."""
    size = np.array([10, 6, 4])
    scaled = Cube(size.tolist(), voxel_size=0.2).scale(by)
    made = Cube((size * by).tolist(), voxel_size=0.2)
    np.testing.assert_array_equal(scaled.grid.res_vector, made.grid.res_vector)
    np.testing.assert_allclose(scaled.grid.box(), made.grid.box(), atol=1e-6)
    np.testing.assert_array_equal(scaled.render_volume(), made.render_volume())
    # Moved and turned by a right angle, no voxel has to change
    moved = scaled.translate([1, 0, 0])
    np.testing.assert_array_equal(moved.grid.res_vector, made.grid.res_vector)
