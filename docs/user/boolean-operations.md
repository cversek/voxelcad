# Boolean Operations

Combine parts with Python operators. Any part will do: a shape, a transformed part, an imported one, or the result of another boolean.

## Operators

| Operator | Name | Result |
|----------|------|--------|
| `a \| b` | Union | Everything in either shape. For many: `union_all([a, b, ...])` |
| `a & b` | Intersection | Only where both overlap |
| `a - b` | Difference | `a` with `b` carved out |
| `a ^ b` | XOR | Where exactly one shape exists |
| `~a` | Invert | What the box of `a` holds besides `a`: see [Inversion](#inversion) |

## Basic Usage

```python
from voxelcad import Sphere, Cube

s = Sphere(r=4, voxel_size=0.2)
c = Cube(size=6, voxel_size=0.2, center=True)

hollow = s - Sphere(r=3.5, voxel_size=0.2)    # a closed shell
bowl = hollow - Cube(size=8, voxel_size=0.2).translate([-4, -4, 0])
rounded_cube = s & c
combined = s | c
```

| Bowl | Rounded cube | Combined |
|:-------------:|:------------:|:--------:|
| ![Bowl](_images/boolean-operations/basic-usage_0_bowl.png) | ![Rounded cube](_images/boolean-operations/basic-usage_0_rounded_cube.png) | ![Combined](_images/boolean-operations/basic-usage_0_combined.png) |

## Chaining

The result is a part like any other:

```python
from voxelcad import Sphere, Cube, Cylinder

body = Cube(size=6, voxel_size=0.2, center=True)
hole = Cylinder(h=8, r=1.5, center=True, voxel_size=0.2)

# Cube with a cylindrical hole, intersected with a sphere
result = (body - hole) & Sphere(r=4, voxel_size=0.2)
```

![Chained boolean result](_images/boolean-operations/chaining_0_result.png)

Nothing is computed until you call `plot()`, `export()` or `render_volume()`, so building up a part is cheap.

## Grid Matching

Give all operands the same `voxel_size`. All parts of a boolean are evaluated on one set of voxels, and the finest size counts for all of them:

```python
from voxelcad import Sphere, Cube

a = Sphere(r=5, voxel_size=0.1)
b = Cube(size=8, voxel_size=0.2, center=True)
result = a & b      # all at 0.1: 8 times the voxels of 0.2
```

![Grid matching result](_images/boolean-operations/grid-matching_0_result.png)

Shapes lose nothing by that, but it costs memory and time: one part of 0.01 among parts of 0.2 makes 8000 times as many voxels. A warning tells when the sizes are more than a factor of 2 apart. Parts from [`from_mesh()`](importing.md) keep the coarse steps they were made with.

The grid is only as large as the result can be: the box around both for `|` and `^`, the box of `a` for `a - b`, and what the boxes share for `a & b`. A cutter can be as large as you like. Each operand is evaluated only where it is, so a plate with hundreds of holes is [quick](performance-guide.md#booleans-and-transforms). `result.grid` therefore differs from `a.grid`; compare positions in mm, not indices.

## Difference vs XOR

`a - b` keeps only what is in `a`; `a ^ b` keeps what is in one of the two, whichever.

```python
from voxelcad import Sphere, Cube

s = Sphere(r=4, voxel_size=0.2)
c = Cube(size=6, voxel_size=0.2, center=True)

diff = s - c   # what of the sphere sticks out of the cube
xor = s ^ c    # that, and the corners of the cube
```

| Difference (`s - c`) | XOR (`s ^ c`) |
|:---------------------:|:-------------:|
| ![Difference](_images/boolean-operations/difference-vs-xor_0_diff.png) | ![XOR](_images/boolean-operations/difference-vs-xor_0_xor.png) |

## Inversion

`~a` gives what the box around `a` holds besides `a`: for a sphere the box around it with a ball-shaped hole, not all of space without the sphere, and nothing for a `Cube`. The box follows from the shapes, not from the voxels: a cut doesn't make it smaller, and a turned part has the box around its turned box. A part made from an array has no other box than its grid.

So `block & ~part` loses whatever of the block lies outside the part's box. To make a negative mold, subtract:

```python
from voxelcad import Sphere, Cube

block = Cube(size=8, voxel_size=0.2, center=True)
part = Sphere(r=3, voxel_size=0.2).translate([0, 0, 4])
mold = block - part  # block with half a ball cut out of its top
```

![Negative mold](_images/boolean-operations/inversion_0_mold.png)

Inversion is computed at once, the other operators when the result is needed.
