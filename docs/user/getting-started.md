# Getting Started

## Installation

```bash
conda create -n voxelcad python=3.10
conda activate voxelcad
conda install -c conda-forge pyvista ipython c-compiler
pip install git+https://github.com/cversek/voxelcad
```

Without conda the last line is enough, if there is a C compiler: it also compiles VoxelCAD's kernel. If that fails, VoxelCAD still installs, but it is slow and cannot do the default export; importing it then says why. See [Troubleshooting](troubleshooting.md#the-compiled-kernel-is-missing).

## Your First Model

```python
from voxelcad import Sphere

s = Sphere(r=5, voxel_size=0.1)
s.plot()
```

![Sphere](_images/getting-started/your-first-model_0_s.png)

A part is a block of small cubes, voxels, each filled or empty. `voxel_size` is the length of their edges, in mm like all lengths. Smaller voxels show finer detail and take more memory: half the size, eight times the memory. Begin with a hundredth of the part's longest side, and always give it. Without it you get 0.01 mm, very fine for all but the smallest parts.

## Boolean Operations

```python
from voxelcad import Sphere, Cube

s = Sphere(r=4, voxel_size=0.2)
c = Cube(size=6, voxel_size=0.2, center=True)

union        = s | c   # everything in either shape
intersection = s & c   # only where both shapes overlap
difference   = c - s   # cube with sphere carved out
xor          = s ^ c   # where exactly one shape exists
```

| Union | Intersection | Difference | XOR |
|:-----:|:------------:|:----------:|:---:|
| ![Union](_images/getting-started/boolean-operations_0_union.png) | ![Intersection](_images/getting-started/boolean-operations_0_intersection.png) | ![Difference](_images/getting-started/boolean-operations_0_difference.png) | ![XOR](_images/getting-started/boolean-operations_0_xor.png) |

Give all parts of a boolean the same `voxel_size`. More in [Boolean Operations](boolean-operations.md).

## Transforms

```python
from voxelcad import Cube

box = Cube(size=[6, 3, 1.5], voxel_size=0.1)

moved   = box.translate([0, 0, 5])     # up by 5 mm
rotated = box.rotate_x(45)             # degrees
scaled  = box.scale([1, 1, 3])         # three times as high
```

| Rotated | Scaled |
|:-------:|:------:|
| ![Rotated](_images/getting-started/transforms_0_rotated.png) | ![Scaled](_images/getting-started/transforms_0_scaled.png) |

Each gives a new part. More in [Transforms](transforms.md).

<a id="3mf"></a>
<a id="export-methods"></a>
## Export to STL

```python
from voxelcad import Sphere, Cube

model = Sphere(r=5, voxel_size=0.1) & Cube(size=8, voxel_size=0.1, center=True)
model.export("output.stl")
model.export("output.3mf")      # smaller, and it states its unit
```

![Sphere-Cube intersection](_images/getting-started/export-to-stl_0_model.png)

The surface is smoothed, and any slicer can load it. **For a fit, thin walls or letters add `mc_stride=1`**: by default every second sample is kept, and a wall under 3 voxels, a rod under 4 or a low letter can suffer. More in [Exporting](exporting.md).

## Next Steps

<a id="start-from-an-existing-part"></a>
<a id="a-closed-mesh-under-a-size-limit"></a>
<a id="surface-texture"></a>
<a id="cdt-distance-field"></a>
<a id="resolution-and-memory"></a>

| | |
|---|---|
| [Geometry Catalog](geometry-catalog.md) | All shapes, gyroid lattices, text |
| [Boolean Operations](boolean-operations.md) | Cutting, joining, molds |
| [Transforms](transforms.md) | Order, scaling, what happens to the voxels |
| [Importing](importing.md) | Start from an STL file or an array |
| [Exporting](exporting.md) | Options, thin walls, fits, offsets, warnings, distance field |
| [Finishing a Mesh](finishing.md) | Fewer triangles, closed or not, surface texture |
| [Hollowing a Part](hollowing.md) | Less material: a shell with drain holes |
| [Manufacturing Checks](manufacturing-checks.md) | Can it be printed or cast? |
| [Performance Guide](performance-guide.md) | Voxel size, memory, speed |
| [Troubleshooting](troubleshooting.md) | Messages and what to do |
