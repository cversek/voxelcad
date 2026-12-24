# Geometry Catalog

All primitives inherit from `VoxelModel` and support boolean operations, transforms, plotting, and STL export.

## Sphere

```python
Sphere(r, voxel_size=None)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `r` | float | Radius |
| `voxel_size` | float | Voxel edge length (default: from `ENV.voxel_size`) |

Centered at origin. Bounding box: `[-r, r]` on all axes.

```python
from voxelcad import Sphere

sphere = Sphere(r=5, voxel_size=0.2)
```

![Sphere](_images/geometry-catalog/sphere_0_sphere.png)

## Cube

```python
Cube(size, voxel_size=None, center=False)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `size` | float or [x, y, z] | Edge length, or the three sides of a box |
| `voxel_size` | float | Voxel edge length. It comes second: `Cube(40, 30)` is a cube of 40, not a box |
| `center` | bool | If True, center at origin. If False, corner at origin. |

```python
from voxelcad import Cube

cube = Cube(size=8, voxel_size=0.2, center=True)
box = Cube([40, 30, 20], voxel_size=0.2)      # from the origin to (40, 30, 20)
```

![Cube](_images/geometry-catalog/cube_0_cube.png)

## Cylinder

```python
Cylinder(h, r=None, r1=None, r2=None, center=False, voxel_size=None)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `h` | float | Height (along Z axis) |
| `r` | float | Radius (uniform). Mutually exclusive with `r1`/`r2`. |
| `r1` | float | Radius at bottom (z=0). Use with `r2` for cones/tapers. |
| `r2` | float | Radius at top (z=h). Set `r2 < r1` for a cone. |
| `center` | bool | If True, center vertically at origin. |

```python
from voxelcad import Cylinder

cylinder = Cylinder(h=8, r=3, center=True, voxel_size=0.2)
cone = Cylinder(h=8, r1=4, r2=0, voxel_size=0.2)
```

| Cylinder | Cone |
|:--------:|:----:|
| ![Cylinder](_images/geometry-catalog/cylinder_0_cylinder.png) | ![Cone](_images/geometry-catalog/cylinder_0_cone.png) |

## GyroidCube

```python
GyroidCube(size, lattice_param=[1.0, 1.0, 1.0], structure_param=0.0,
           phi=[0.0, 0.0, 0.0], thresh1=1.0, thresh2=None, **kwargs)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `size` | float | Edge length of bounding cube |
| `lattice_param` | list[3] or float | Spatial frequency per axis: one cell is `2 / lattice_param` mm long. Higher values = more cells. |
| `structure_param` | float | Shifts the gyroid level surface. `0.0` = standard gyroid. |
| `phi` | list[3] | Phase offsets per axis (radians). |
| `thresh1` | float | Lower threshold: filled is `thresh1 < F < thresh2`. |
| `thresh2` | float or None | Upper threshold, above `thresh1`. Without it `thresh1` is the upper one, and filled is `0 < F < thresh1`. |

The gyroid surface is defined by:

```
F(x,y,z) = cos(ax)*sin(by) + cos(by)*sin(cz) + cos(cz)*sin(ax) - structure_param
```

where `a, b, c` are `pi * lattice_param`, whatever the `size`, plus the phases `phi`. The pattern therefore repeats every `2 / lattice_param` mm: for cells of 10 mm use `lattice_param=0.2`. The default of 1.0 makes cells of 2 mm.

For a wall in the middle between two channels, use `thresh1=-t, thresh2=t`. Its thickness is about `0.41 * t / lattice_param` mm, and about 64 % of `t` is the share that is filled. Measured, for cells of 10 mm:

| `t` | Wall | Filled |
|-----|------|--------|
| 0.2 | 0.4 mm | 13 % |
| 0.4 | 0.8 to 0.9 mm | 26 % |
| 0.6 | 1.2 to 1.4 mm | 39 % |
| 1.0 | 2.3 to 2.5 mm | 66 % |

Cells half as long have walls half as thick. Use a `voxel_size` of a quarter of the wall or less.

```python
from voxelcad.gyroid_cube import GyroidCube

gyroid = GyroidCube(10, voxel_size=0.05)
dense = GyroidCube(10, lattice_param=2.0, voxel_size=0.05)
```

| Standard | Dense lattice |
|:--------:|:-------------:|
| ![Gyroid](_images/geometry-catalog/gyroidcube_0_gyroid.png) | ![Dense](_images/geometry-catalog/gyroidcube_0_dense.png) |

## WigglyGyroidCube

```python
WigglyGyroidCube(size, w_freq=5, w_expon=3, w_amp=0.5, **kwargs)
```

Inherits all `GyroidCube` parameters. Adds sinusoidal modulation to the gyroid amplitude.

| Parameter | Type | Description |
|-----------|------|-------------|
| `w_freq` | float | Frequency of the wiggle modulation |
| `w_expon` | float | Exponent applied to the modulation |
| `w_amp` | float | Amplitude of the wiggle effect |

```python
from voxelcad.gyroid_cube import WigglyGyroidCube

wiggly = WigglyGyroidCube(10, thresh1=-0.5, thresh2=0.5, voxel_size=0.05)
```

![WigglyGyroidCube](_images/geometry-catalog/wigglygyroidcube_0_wiggly.png)

## HyperWigglyGyroidCube

```python
HyperWigglyGyroidCube(size, w_freq=5, w_expon=3, w_amp=0.5, **kwargs)
```

Same parameters as `WigglyGyroidCube` with a more extreme modulation pattern.

```python
from voxelcad.gyroid_cube import HyperWigglyGyroidCube

hyperwiggly = HyperWigglyGyroidCube(10, thresh1=-0.5, thresh2=0.5, voxel_size=0.05)
```

![HyperWigglyGyroidCube](_images/geometry-catalog/hyperwigglygyroidcube_0_hyperwiggly.png)

## Text and Other Outlines

There is no text primitive. PyVista makes letters as a closed mesh, and `from_mesh` turns them into a part:

```python
import pyvista as pv
from voxelcad import Cube, VoxelModel

# 8 mm high, 2 mm deep, with the middle at the origin
text = pv.Text3D("VoxelCAD", height=8, depth=2)
letters = VoxelModel.from_mesh(text, voxel_size=0.1)

plate = Cube([60, 14, 3], voxel_size=0.1)
raised = plate | letters.translate([30, 7, 3])      # 1 mm above the plate
engraved = plate - letters.translate([30, 7, 3])    # 1 mm deep
raised.export("sign.stl", mc_stride=1)
```

Give the letters their final height in `Text3D`: they are voxels afterwards, and scaling them up shows the steps. Strokes need at least 2 voxels, and `mc_stride=1`.

## Common Parameters

All primitives accept `**kwargs` passed through to `VoxelModel`:

| Parameter | Type | Description |
|-----------|------|-------------|
| `voxel_size` | float | Voxel edge length. Smaller = finer detail, more memory. |

If `voxel_size` is omitted, the global default from `voxelcad.ENV.voxel_size` is used. That is 0.01 mm unless you set it, very fine for all but the smallest parts: a cube of 40 mm would take 8 GB. When a part needs more than half of the free memory, rendering stops with a `MemoryError` that names a size that would fit.

When a part is not a whole number of voxels long, the count is rounded up and the voxels are made slightly smaller, so the part keeps its size. `model.grid.voxel_size_vector` holds the real size.

## Shared Methods

All primitives inherit from `VoxelModel`:

| Method | Description |
|--------|-------------|
| `model.plot()` | Interactive 3D visualization (requires PyVista) |
| `model.export(path)` | Export surface mesh to an STL or 3MF file |
| `model.translate([x, y, z])` | Return translated copy |
| `model.rotate_x(deg)` / `rotate_y` / `rotate_z` | Return rotated copy |
| `model.scale([sx, sy, sz])` | Return scaled copy |
| `model | other` | Boolean union |
| `model & other` | Boolean intersection |
| `model - other` | Boolean difference |
| `model ^ other` | Boolean XOR |
| `~model` | What the box of the model holds besides the model |
