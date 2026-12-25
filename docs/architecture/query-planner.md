# Query Planner

How a boolean is rendered. `(A & B) | (C - D)` is a tree of `CSGModel` nodes. Rendering each node on a grid of its own would look voxels up again and again; instead all shapes are rendered on one grid, and the rest is byte by byte.

## The Node

```python
class CSGModel(VoxelModel):
    def __init__(self, left, op, right):
        self.left = left      # any VoxelModel
        self.op = op          # 'or', 'and', 'xor', 'sub'
        self.right = right
        self._all_voxels = left._tree_grid() | right._tree_grid()
        self._box = _box_of(op, left._own_box(), right._own_box())
        self.grid = self._all_voxels.around(*self._box)
```

(Shortened.) So the grid is known before anything is rendered:

1. **All voxels**: the grid around every shape, at the finest voxel size. It decides where the voxels lie. Nothing of this size is allocated.
2. **The box of the result**, outside which no voxel can be filled: the box around both for `or` and `xor`, what they share for `and`, that of the left side for `sub`. These are the boxes of the shapes, without the room around them.

`VoxelGrid.around(box)` cuts the block out of all voxels that holds the box and four voxels of room. It starts at a multiple of eight voxels, so an `mc_stride` of 1, 2 or 4 samples the same voxels as on the whole, and the mesh is the same.

`~a` is the box of `a` minus `a`.

## The Plan

`_plan_execution()` walks the tree once, children before parents, and gives:

- `leaves`: the parts to render. A `CSGModel` whose `voxel_data` was replaced by hand is a leaf too: those voxels are the part.
- `operations`: `(op, left, right)` in the order of evaluation. An operand from 0 on is a leaf; -1 is the result of the first operation, -2 of the second.
- `common_grid`: the grid of the result.

```python
part = (Sphere(3) & Cube(5, center=True)) | Cylinder(10, r=2)
```

gives the leaves `[Sphere, Cube, Cylinder]` and the operations `[('and', 0, 1), ('or', -1, 2)]`.

## Rendering

1. `_check_fits` compares the volumes needed at once with half of the free memory.
2. The operations run in order. An operand is rendered when its turn comes, and a result is dropped once it is used, so a chain of any length holds [three volumes](memory-model.md#peak).
3. Each leaf is evaluated only on the block of the grid where it is, and its bytes are put into place. For that the rows must be whole bytes: `VoxelGrid.widened()` adds up to seven columns, which are cut off in the end.
4. Two volumes are combined with `np.bitwise_or`, `and` or `xor`; `sub` is `a & ~b`.

## Limits

- **A union that is spread out** has a large grid with many empty voxels.
- **The finest voxel size wins.** Beyond a factor of 2 the operators warn.
- **A repeated part is evaluated each time**: `p = p | p.translate(d)`, ten times, makes 1024 shapes. Each takes only the voxels where it is.
- **Arrays and meshes** have no shape to evaluate; the nearest voxel is looked up.
