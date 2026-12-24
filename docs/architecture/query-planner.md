# Query Planner

How VoxelCAD optimizes CSG tree evaluation.

## Problem

A CSG expression like `(A & B) | (C - D)` builds a tree of operation nodes. Naive evaluation would render and combine pairwise, materializing intermediate volumes at each step. The query planner flattens this tree into a single render-then-combine pass.

## CSGModel Tree Structure

Each boolean operation between non-same-grid operands creates a `CSGModel` node:

```python
class CSGModel(VoxelModel):
    def __init__(self, left, op, right):
        self.left = left      # VoxelModel or CSGModel
        self.op = op          # 'or', 'and', 'xor', 'sub'
        self.right = right    # VoxelModel or CSGModel
        self._all_voxels = left._tree_grid() | right._tree_grid()
        self._box = _box_of(op, left._own_box(), right._own_box())
        self.grid = self._all_voxels.around(*self._box)
```

A transform of a CSGModel goes down to its leaves and gives another CSGModel. `~a` is the box of `a` minus `a`.

CSGModel nodes are lazy — no rendering happens until `render_volume()` is called.

## Execution Planning

When `render_volume()` is called, the planner traverses the tree once:

```python
def _plan_execution(self):
    plan = ExecutionPlan(common_grid=self.grid)
    self._collect_leaves(plan.leaves, plan.operations)
    return plan
```

### Leaf Collection

`_collect_leaves` walks the tree in postfix order:

- **Leaf nodes** (VoxelModel, TransformedModel, primitives): added to the leaf list with their index
- **Internal nodes** (CSGModel): recurse left and right, then record `(op, left, right)` in the operations list. An operand from 0 on is a leaf, -1 the result of the first operation, -2 of the second
- A CSGModel whose `voxel_data` was replaced by hand is a leaf: those voxels are the part

The result is two parallel structures:
- `leaves`: flat list of renderable models
- `operations`: list of `(op, left, right)` tuples in the order of evaluation

### Common Grid Computation

Two things are settled when the node is made, each from the same of its operands:

1. **All voxels**: the grid around every leaf, at the finest voxel size. It decides where the voxels lie. Nothing of this size is ever allocated.
2. **The box of the result**, outside which no voxel can be filled: the box around both for `or` and `xor`, what they share for `and`, that of the left side for `sub`. Boxes are those of the shapes, without the room around them.

`VoxelGrid.around(box)` then cuts the block out of all voxels that holds the box and four voxels of room. It starts at a multiple of eight voxels, so an `mc_stride` of 1, 2 or 4 samples the same voxels as on the whole, and the mesh is the same. The block takes its cell centers from the whole, number by number: a voxel cannot flip by rounding.

## Execution

Before anything is allocated, `_check_fits` compares the packed volumes needed at once with half of the free memory.

Operations then run in postfix order. An operand is rendered when its turn comes, and a result is dropped once it is used, so a chain of any length holds three volumes: two operands and their result.

Each leaf is evaluated through `render_on_grid(part, M4inv)` on the block of the grid where it is, and its bytes are put into place. For that the rows of the grid must be whole bytes: `VoxelGrid.widened()` adds up to seven columns, which are cut off in the end. For primitives this evaluates geometry via Cython kernels; for transformed models the inverse matrix is passed through.

All arrays share one grid, so the operations are byte-level `numpy` ops, the same fast path as Tier 1.

## Operation Map

```python
_BYTEWISE_OP_MAP = {
    'or':  np.bitwise_or,
    'and': np.bitwise_and,
    'xor': np.bitwise_xor,
    'sub': _without,        # a & ~b, without a third array
}
```

`sub` (difference) is implemented as `A AND (NOT B)` — two byte-level operations.

## Example

```python
result = (Sphere(3) & Cube(5, center=True)) | Cylinder(10, r=2)
```

Tree:

```
        OR
       /  \
     AND   Cylinder
    /   \
Sphere  Cube
```

Planner output:
- `leaves`: [Sphere, Cube, Cylinder]
- `operations`: [('and', 0, 1), ('or', -1, 2)]
- `common_grid`: around what sphere and cube share, and the cylinder

Three render calls (expensive), two byte-level combinations (cheap).

## Design Constraints

- **The grid grows with the spread of a union**: Widely separated objects produce a large common grid with many empty voxels.
- **Voxel size mismatch**: The finest voxel size wins, which can multiply the voxels. Beyond a factor of 2 the operators warn.
- **Repeated copies are leaves of their own**: `p = p | p.translate(d)`, ten times, evaluates 1024 shapes. Each takes only the voxels where it is.
- **Data is resampled**: A leaf from an array or `from_mesh()` has no shape to evaluate; the nearest voxel is looked up.
