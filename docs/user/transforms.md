# Transforms

Move, rotate, and scale models after construction. All transform methods return a new model - the original is unchanged.

## Methods

| Method | Arguments | Description |
|--------|-----------|-------------|
| `translate(v)` | `v`: [x, y, z] | Shift position |
| `rotate_x(deg)` | `deg`: float | Rotate around X axis |
| `rotate_y(deg)` | `deg`: float | Rotate around Y axis |
| `rotate_z(deg)` | `deg`: float | Rotate around Z axis |
| `scale(v)` | `v`: float or [sx, sy, sz] | Uniform or per-axis scale |

## Basic Usage

```python
from voxelcad import Sphere, Cylinder

s = Sphere(r=3, voxel_size=0.2)
moved = s.translate([0, 0, 10])     # shift 10 units along Z
rotated = s.rotate_z(45)            # 45 degrees around Z
scaled = s.scale([2, 1, 0.5])       # stretch X, squash Z
uniform = s.scale(2.0)              # double all axes
```

| Translated | Rotated | Scaled | Uniform scale |
|:----------:|:-------:|:------:|:-------------:|
| ![Translated](_images/transforms/basic-usage_0_moved.png) | ![Rotated](_images/transforms/basic-usage_0_rotated.png) | ![Scaled](_images/transforms/basic-usage_0_scaled.png) | ![Uniform](_images/transforms/basic-usage_0_uniform.png) |

All angles are in degrees.

## Chaining

Transforms chain left-to-right. Each call composes into a single 4x4 matrix - no intermediate rendering:

```python
from voxelcad import Cylinder

arm = Cylinder(h=10, r=1, voxel_size=0.2)

# Rotate, then move into position
placed = arm.rotate_x(90).translate([5, 0, 0])
```

![Chained transform](_images/transforms/chaining_0_placed.png)

The order matters. `rotate then translate` puts the rotated object at (5,0,0). `translate then rotate` rotates the already-displaced object around the origin.

```python
from voxelcad import Cylinder

arm = Cylinder(h=10, r=1, voxel_size=0.2)

# These produce different results:
a = arm.rotate_z(45).translate([5, 0, 0])   # rotate in place, then shift
b = arm.translate([5, 0, 0]).rotate_z(45)   # shift first, then orbit around origin
```

## Lazy Evaluation

Transforms don't render immediately. They store a matrix and evaluate when you call `plot()`, `export()`, or `render_volume()`. This means chaining many transforms is cheap:

```python
from voxelcad import Sphere

model = Sphere(r=2, voxel_size=0.1)
result = model.translate([1,0,0]).rotate_z(30).scale(1.5).translate([0,5,0])
# No computation until:
result.plot()
```

![Lazy evaluation result](_images/transforms/lazy-evaluation_0_result.png)

## Transforms + Booleans

Transforms and booleans compose freely:

```python
from voxelcad import Sphere, Cylinder

# Ice cream cone
scoop = Sphere(r=3, voxel_size=0.2)
cone = Cylinder(h=8, r1=3, r2=0, voxel_size=0.2)

scoop_up = scoop.translate([0, 0, 8])    # lift scoop above cone
ice_cream = scoop_up | cone               # combine
tilted = ice_cream.rotate_x(15)           # tilt the whole thing
```

| Scoop raised | Ice cream cone | Tilted |
|:------------:|:--------------:|:------:|
| ![Scoop up](_images/transforms/transforms-booleans_0_scoop_up.png) | ![Ice cream](_images/transforms/transforms-booleans_0_ice_cream.png) | ![Tilted](_images/transforms/transforms-booleans_0_tilted.png) |

A transform of a boolean result goes to the parts it is made of: `(a - b).scale(10)` is the same as `a.scale(10) - b.scale(10)`. Every shape is evaluated in its new place and size, so nothing gets coarser, in whatever order you work.

The exception is a part that is voxels and no shape: one made with `from_mesh()` or from an array. A transform looks its voxels up, the nearest one each time. Scaled up by more than 1.5 its steps show, and a warning says so. Scale the mesh instead, before `from_mesh()`.

## Arbitrary Rotation

For rotations around an arbitrary axis, use `rotate()`:

```python
from voxelcad import Sphere

model = Sphere(r=3, voxel_size=0.2)
rotated = model.rotate([1, 1, 0], 45)  # 45 degrees around the (1,1,0) axis
```

![Arbitrary rotation](_images/transforms/arbitrary-rotation_0_rotated.png)

The axis vector is normalized internally.

## Scale Caveats

Voxels keep their size. A part scaled to ten times its length has ten times as many voxels along each axis and takes a thousand times the memory; one scaled down has fewer, and thin walls can fall between them. So choose `voxel_size` for the size the part has in the end:

```python
from voxelcad import Sphere

# Thin disk: 1 mm thick in the end, 20 voxels
disk = Sphere(r=5, voxel_size=0.05).scale([1, 1, 0.1])
```

![Thin disk](_images/transforms/scale-caveats_0_disk.png)
