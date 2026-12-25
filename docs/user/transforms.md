# Transforms

Move, rotate and scale parts. Each method returns a new part; the original is unchanged.

## Methods

| Method | Arguments | Description |
|--------|-----------|-------------|
| `translate(v)` | `v`: [x, y, z] | Shift position |
| `rotate_x(deg)` | `deg`: float | Rotate around X axis |
| `rotate_y(deg)` | `deg`: float | Rotate around Y axis |
| `rotate_z(deg)` | `deg`: float | Rotate around Z axis |
| `rotate(axis, deg)` | `axis`: [x, y, z] of any length | Rotate around any axis |
| `scale(v)` | `v`: float or [sx, sy, sz] | Scale all axes alike, or each |

Angles are in degrees. Rotation and scaling are around the origin, not around the middle of the part.

## Basic Usage

```python
from voxelcad import Cube

box = Cube(size=[6, 3, 1.5], voxel_size=0.1)
moved = box.translate([0, 0, 10])    # 10 mm up
rotated = box.rotate_x(45)           # 45 degrees around X
scaled = box.scale([1, 1, 3])        # three times as high
uniform = box.scale(2.0)             # twice as large
```

| Rotated | Scaled |
|:-------:|:------:|
| ![Rotated](_images/transforms/basic-usage_0_rotated.png) | ![Scaled](_images/transforms/basic-usage_0_scaled.png) |

## Chaining

Transforms apply from left to right:

```python
from voxelcad import Cylinder

arm = Cylinder(h=10, r=1, voxel_size=0.2)

# Rotate, then move into position
placed = arm.rotate_x(90).translate([5, 0, 0])
```

![Chained transform](_images/transforms/chaining_0_placed.png)

The order matters:

```python
from voxelcad import Cylinder

arm = Cylinder(h=10, r=1, voxel_size=0.2)

a = arm.rotate_x(45).translate([0, 5, 0])   # tilt it where it is, then move it
b = arm.translate([0, 5, 0]).rotate_x(45)   # move it, then swing it around the origin
```

## Which Way It Turns

By the right hand: with the thumb along the axis, the fingers show the turn.

| | Takes | and |
|---|---|---|
| `rotate_x(90)` | +y to +z | +z to -y |
| `rotate_y(90)` | +z to +x | +x to -z |
| `rotate_z(90)` | +x to +y | +y to -x |

So `rotate_x(-90)` lays an upright cylinder along +y.

<a id="lazy-evaluation"></a>
## Nothing Is Computed Yet


Transforms wait until you call `plot()`, `export()` or `render_volume()`. A chain becomes one matrix, so its length costs nothing and nothing gets coarser on the way.

## Transforms + Booleans

```python
from voxelcad import Sphere, Cylinder

scoop = Sphere(r=3, voxel_size=0.2)
cone = Cylinder(h=8, r1=0, r2=3, voxel_size=0.2)

scoop_up = scoop.translate([0, 0, 8])    # lift scoop above cone
ice_cream = scoop_up | cone               # combine
tilted = ice_cream.rotate_x(15)           # tilt the whole thing
```

| Ice cream cone | Tilted |
|:--------------:|:------:|
| ![Ice cream](_images/transforms/transforms-booleans_0_ice_cream.png) | ![Tilted](_images/transforms/transforms-booleans_0_tilted.png) |

A transform of a boolean goes to the parts it is made of: `(a - b).scale(10)` is the same as `a.scale(10) - b.scale(10)`. Every shape is evaluated in its new place and size, so nothing gets coarser, in whatever order you work.

The exception is a part that is voxels and no shape, from a mesh or an array: see [Scale and Turn It First](importing.md#scale-and-turn-it-first).

## Arbitrary Rotation

```python
from voxelcad import Cube

model = Cube(size=[6, 3, 1.5], voxel_size=0.1, center=True)
rotated = model.rotate([1, 1, 0], 45)  # 45 degrees around the (1, 1, 0) axis
```

![Arbitrary rotation](_images/transforms/arbitrary-rotation_0_rotated.png)

## Scale Caveats

Voxels keep their size. A part scaled to ten times its length has ten times as many voxels along each axis and takes a thousand times the memory; one scaled down has fewer, and thin walls can fall between them. So choose `voxel_size` for the size the part has in the end:

```python
from voxelcad import Sphere

# Thin disk: 1 mm thick in the end, 20 voxels
disk = Sphere(r=5, voxel_size=0.05).scale([1, 1, 0.1])
```

![Thin disk](_images/transforms/scale-caveats_0_disk.png)
