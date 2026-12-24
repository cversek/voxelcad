# Boolean Operations

Combine models using Python operators. Both operands must be `VoxelModel` instances (primitives, CSG results, or transformed models).

## Operators

| Operator | Name | Result |
|----------|------|--------|
| `a \| b` | Union | Everything in either shape |
| `a & b` | Intersection | Only where both overlap |
| `a - b` | Difference | `a` with `b` carved out |
| `a ^ b` | XOR | Where exactly one shape exists |
| `~a` | Invert | Everything in the bounding box of `a` that is not in `a`: nothing for a `Cube` |

## Basic Usage

```python
from voxelcad import Sphere, Cube

s = Sphere(r=4, voxel_size=0.2)
c = Cube(size=6, voxel_size=0.2, center=True)

hollow = s - Sphere(r=3.5, voxel_size=0.2)   # hollow sphere
rounded_cube = s & c                           # sphere-clipped cube
combined = s | c                               # merged shape
```

| Hollow sphere | Rounded cube | Combined |
|:-------------:|:------------:|:--------:|
| ![Hollow](_images/boolean-operations/basic-usage_0_hollow.png) | ![Rounded cube](_images/boolean-operations/basic-usage_0_rounded_cube.png) | ![Combined](_images/boolean-operations/basic-usage_0_combined.png) |

## Chaining

Operations return models that support further operations:

```python
from voxelcad import Sphere, Cube, Cylinder

body = Cube(size=6, voxel_size=0.2, center=True)
hole = Cylinder(h=8, r=1.5, center=True, voxel_size=0.2)

# Cube with a cylindrical hole, intersected with a sphere
result = (body - hole) & Sphere(r=4, voxel_size=0.2)
```

![Chained boolean result](_images/boolean-operations/chaining_0_result.png)

Chained operations build a lazy CSG tree. Nothing renders until you call `plot()`, `export()`, or `render_volume()`.

## Grid Matching

For best performance, use the same `voxel_size` on all operands:

```python
from voxelcad import Sphere, Cube

# Fast: same voxel_size, byte-level bitwise ops
a = Sphere(r=5, voxel_size=0.1)
b = Cube(size=8, voxel_size=0.1, center=True)
result = a & b  # direct bitwise_and on packed arrays

# Slower: the finer voxel_size, 0.1, is used for both
a = Sphere(r=5, voxel_size=0.1)
b = Cube(size=8, voxel_size=0.2, center=True)
result = a & b  # renders both to common grid first
```

![Grid matching result](_images/boolean-operations/grid-matching_0_result.png)

When operands share the same grid (same voxel_size and overlapping bounds), VoxelCAD uses byte-level bitwise operations on packed arrays - effectively instant. When grids differ, all operands render to a common grid before combining.

That grid is only as large as the result can be: the box around both for `|` and `^`, the box of `a` for `a - b`, and what the boxes share for `a & b`. A cutter can be as large as you like. Each operand is evaluated only where it is, so a plate with hundreds of holes is quick.

## Difference vs XOR

Difference (`-`) is asymmetric: `a - b` removes `b` from `a`, keeping only parts of `a` that don't overlap with `b`.

XOR (`^`) is symmetric: `a ^ b` keeps everything that's in exactly one of the two shapes.

```python
from voxelcad import Sphere, Cube

s = Sphere(r=4, voxel_size=0.2)
c = Cube(size=6, voxel_size=0.2, center=True)

diff = s - c   # sphere with cube-shaped bite taken out
xor = s ^ c    # shell-like shape where they don't overlap
```

| Difference (`s - c`) | XOR (`s ^ c`) |
|:---------------------:|:-------------:|
| ![Difference](_images/boolean-operations/difference-vs-xor_0_diff.png) | ![XOR](_images/boolean-operations/difference-vs-xor_0_xor.png) |

## Inversion

`~model` is what the box of the model holds besides the model. Outside that box it is empty: for a sphere it gives the box around the sphere with a ball-shaped hole, not all of space without the sphere. The box follows from the shapes, not from the voxels: a cut doesn't make it smaller, a turned part has the box around its turned box, and two parts that touch at a face share something.

So `block & ~part` loses whatever of the block lies outside the part's box. To make a negative mold, subtract:

```python
from voxelcad import Sphere, Cube

block = Cube(size=8, voxel_size=0.2, center=True)
part = Sphere(r=3, voxel_size=0.2).translate([0, 0, 4])
mold = block - part  # block with half a ball cut out of its top
```

![Negative mold](_images/boolean-operations/inversion_0_mold.png)

Inversion renders at once, the other operators when the result is needed.
