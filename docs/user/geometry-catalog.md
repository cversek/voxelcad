# Geometry Catalog

The shapes that VoxelCAD can make. Lengths are in mm. All of them can be combined, moved, plotted and exported in the same way: see [Shared Methods](#shared-methods).

| Shape | In short |
|-------|----------|
| [Sphere](#sphere) | `Sphere(r=5)` |
| [Cube](#cube) | `Cube(8)`, or a box: `Cube([40, 30, 20])` |
| [Cylinder](#cylinder) | `Cylinder(h=8, r=3)`, or a cone with `r1` and `r2` |
| [GyroidCube](#gyroidcube) | A lattice of curved walls |
| [WigglyGyroidCube](#wigglygyroidcube), [HyperWigglyGyroidCube](#hyperwigglygyroidcube) | Gyroids with an uneven wall |
| [Text](#text-and-other-outlines) | By way of a mesh |
| Any closed mesh | See [Importing](importing.md) |

All take [`voxel_size`](#common-parameters).

## Sphere

```python
Sphere(r, voxel_size=None)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `r` | float | Radius |

Centered at the origin.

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
| `center` | bool | True: the middle at the origin. False: a corner |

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
| `r` | float | Radius. Give this, or `r1` and `r2` |
| `r1`, `r2` | float | Radius at the bottom and at the top, for a cone |
| `center` | bool | True: the middle at the origin. False: the bottom at z=0. The axis is on Z either way |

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
| `size` | float or [x, y, z] | The box that holds the lattice; also takes `center`, as `Cube` does |
| `lattice_param` | float or [x, y, z] | One cell is `2 / lattice_param` mm long |
| `structure_param` | float | Subtracted from F, below: makes one channel wider and the other narrower |
| `phi` | [x, y, z] | Shifts the pattern, in radians |
| `thresh1` | float | Lower threshold: filled is `thresh1 < F < thresh2`. |
| `thresh2` | float or None | Upper threshold, above `thresh1`. Without it `thresh1` is the upper one, and filled is `0 < F < thresh1`. |

The gyroid surface is defined by:

```
F(x,y,z) = cos(ax)*sin(by) + cos(by)*sin(cz) + cos(cz)*sin(ax) - structure_param
```

where `a, b, c` are `pi * lattice_param`; the phases `phi` are added to `ax`, `by` and `cz`. The size of a cell does not depend on `size`: for cells of 10 mm use `lattice_param=0.2`. The default of 1.0 makes cells of 2 mm.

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

A gyroid whose wall is pushed out in waves to both sides. `thresh1` and `thresh2` must both be given. Takes the parameters of `GyroidCube`, except that `phi` has no effect, and:

| Parameter | Type | Description |
|-----------|------|-------------|
| `w_freq` | float | How close together the waves are |
| `w_expon` | float | How sharp they are |
| `w_amp` | float | How strong they are |

```python
from voxelcad.gyroid_cube import WigglyGyroidCube

wiggly = WigglyGyroidCube(10, thresh1=-0.5, thresh2=0.5, voxel_size=0.05)
```

![WigglyGyroidCube](_images/geometry-catalog/wigglygyroidcube_0_wiggly.png)

## HyperWigglyGyroidCube

```python
HyperWigglyGyroidCube(size, w_freq=5, w_expon=3, w_amp=0.5, **kwargs)
```

The same parameters, and a stronger pattern.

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

Give the letters their final height in `Text3D`: they are [voxels afterwards](importing.md#scale-and-turn-it-first). Strokes need at least 2 voxels, and `mc_stride=1`: at the default stride low letters can vanish [without a warning](exporting.md#what-the-checks-dont-see).

## Common Parameters

`voxel_size` is the length of a voxel's edges, or three lengths. Without it a part takes `voxelcad.ENV.voxel_size`, which is 0.01 mm unless you set it, very fine for all but the smallest parts: a cube of 40 mm would take 8 GB. A size larger than the whole part is refused. How to choose it: see [Resolution Selection](performance-guide.md#resolution-selection).

## Shared Methods

| Method | Description |
|--------|-------------|
| `model.plot()` | Show the voxels in a window; `plot(mode="surf")` shows the smoothed surface |
| `model.export(path)` | Write the surface to an STL or 3MF file: [Exporting](exporting.md) |
| `model.render_surface_mesh()` | The surface as a PyVista mesh: [Finishing a Mesh](finishing.md) |
| `translate`, `rotate_x`, `rotate_y`, `rotate_z`, `rotate`, `scale` | A moved, turned or scaled copy: [Transforms](transforms.md) |
| `\|`, `&`, `-`, `^`, `~` | [Boolean Operations](boolean-operations.md) |
| `union_all(models)` | The union of a list; `from voxelcad import union_all` |
