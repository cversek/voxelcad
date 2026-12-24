# Getting Started

## Installation

```bash
conda create -n voxelcad python=3.10
conda activate voxelcad
conda install -c conda-forge pyvista ipython tqdm c-compiler
pip install git+https://github.com/cversek/voxelcad
```

The last command also compiles the Cython kernel, which needs a C compiler. Without the kernel VoxelCAD still installs, but renders 10-60x slower and cannot do the default smoothing export. See [Troubleshooting](troubleshooting.md#the-compiled-kernel-is-missing).

## Your First Model

```python
from voxelcad import Sphere

s = Sphere(r=5, voxel_size=0.1)
s.plot()
```

![Sphere](_images/getting-started/your-first-model_0_s.png)

`r=5` sets the radius. `voxel_size=0.1` controls resolution: smaller values produce finer detail but use more memory. A good starting point is `voxel_size = size / 100`.

## Boolean Operations

Combine models with Python operators:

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

Both operands should use the same `voxel_size` for best performance.

## Transforms

Move, rotate, and scale models after construction:

```python
s = Sphere(r=3, voxel_size=0.2)

moved   = s.translate([0, 0, 5])     # shift along Z
rotated = s.rotate_z(45)             # degrees
scaled  = s.scale([2, 1, 0.5])       # per-axis scale factors
```

| Translated | Rotated | Scaled |
|:----------:|:-------:|:------:|
| ![Translated](_images/getting-started/transforms_0_moved.png) | ![Rotated](_images/getting-started/transforms_0_rotated.png) | ![Scaled](_images/getting-started/transforms_0_scaled.png) |

Transforms are lazy: they store a matrix and evaluate on demand. Chained transforms compose into a single matrix.

## Start from an Existing Part

`VoxelModel.from_mesh` turns a closed surface into voxels: an STL, PLY, OBJ or 3MF file, or a PyVista mesh. The result
combines with everything else.

```python
import pyvista as pv
from voxelcad import Cylinder, VoxelModel

pv.Box((-2, 2, -2, 2, -1, 1)).triangulate().save("plate.stl")   # any closed part
plate = VoxelModel.from_mesh("plate.stl", voxel_size=0.05)
drilled = plate - Cylinder(h=4, r=1, voxel_size=0.05, center=True)
drilled.export("drilled.3mf")
```

A voxel is filled when its center is inside, so detail finer than a voxel is lost, and a sharp edge comes back a little
round. A surface with holes in it is refused: `voxelcad.mesh_repair.closure_report` counts them. An STL file has no unit
and is taken as millimetres; a 3MF file says its own.

## Export to STL

```python
model = Sphere(r=5, voxel_size=0.1) & Cube(size=8, voxel_size=0.1, center=True)
model.export("output.stl")
```

![Sphere-Cube intersection](_images/getting-started/export-to-stl_0_model.png)

The exported STL can be loaded into any slicer for 3D printing.

### 3MF

```python
model.export("output.3mf")
```

A 3MF file says that its numbers are millimetres, and its triangles share their points, so a slicer opens the part at
the right size and has nothing to sew together. It takes the same options as STL and holds the same triangles in less
than a third of the bytes, but writing takes about six times as long: 1.5 to 2.5 s per million triangles. All pieces of
a part are one object, so they keep their places. A finished mesh goes to `voxelcad.mesh_3mf.save_3mf(mesh, "part.3mf")`.

### Export Methods

VoxelCAD has two export paths:

```python
# Fast path (default): binary scaled smoothing, isovalue=0 only
model.export("fast.stl")                       # method='auto'
model.export("fast.stl", method='fast_smooth')  # explicit

# CDT distance field; works without the compiled kernel, but is no more precise
model.export("cdt.stl", method='cdt')

# For a fit: every voxel counts, and flat faces come out where they are
model.export("precise.stl", mc_stride=1)

# An offset surface, needs scipy
model.export("smaller.stl", isovalue=0.2)      # every surface 0.2 mm further in
model.export("clearance.stl", isovalue=-0.2)   # and 0.2 mm further out
```

`isovalue` moves the whole surface by that distance: a clearance for a fit, or the inside of a shell. Outward, sharp
edges come out round. Inward, a wall thinner than twice the distance goes, and small pieces of it can be left:
`only_largest_component=True` drops them. Before a large step outward use `mc_stride=1`: the offset starts from the
mesh, and a corner or a thin edge that a coarse mesh lost does not grow back. An offset takes about 30 s and 3.4 GB for a lattice of 300 voxels a side,
4 s and 0.9 GB with `mc_stride=2`. The default `'auto'` is the faster of the two methods and lies closer to the voxels.

### A Closed Mesh Under a Size Limit

Print services cap the file size, and a repair tool run on a decimated lattice can drop most of the part.
`watertight_to_budget` decimates once, last, and returns only a closed mesh that kept its volume and its pieces:

```python
from voxelcad import GyroidCube
from voxelcad.mesh_repair import closure_report, watertight_to_budget

part = GyroidCube(10, lattice_param=0.3, thresh1=-0.5, thresh2=0.5, voxel_size=0.2)
mesh = watertight_to_budget(part, max_mb=0.5)      # or target_tris=10000
print(closure_report(mesh))
# {'n_points': 4961, 'n_faces': 9998, 'open_edges': 0, 'nonmanifold_edges': 0, 'watertight': True}
mesh.save("part.stl")
```

It raises `BudgetError` when no such mesh is found, and says what came out. Both functions work on any PyVista mesh
too, also one read back from an STL file.

PyVista's own `mesh.decimate()` opens some meshes, most of all lattices whose walls are hardly a sample thick.
`voxelcad.mesh_repair.decimate`, which `target_reduction` and `watertight_to_budget` use, cannot: a closed mesh stays
closed and keeps its pieces, cavities and holes. So a part of many crumbs cannot get very small, and a warning tells
when `target_reduction` asked for too much. Without the compiled kernel VTK decimates, and `pip install pymeshfix` adds
a tool that `watertight_to_budget` tries on what comes out open.

### Surface Texture

`displace_texture` moves the points of a finished mesh along its normals by a pattern of flat facets. It adds and
removes no triangles, so a closed mesh stays closed. A union with small solids seldom does.

```python
from voxelcad import GyroidCube
from voxelcad.mesh_repair import watertight_to_budget
from voxelcad.mesh_texture import Tier, displace_texture

part = GyroidCube(5, lattice_param=0.3, thresh1=-0.5, thresh2=0.5, voxel_size=0.05)
smooth = part.render_surface_mesh()
rough = displace_texture(smooth, [Tier(period=0.6, amplitude=0.3)], primitive="cube_corner")
print(f"{rough.area / smooth.area:.2f} times the area")
# 1.40 times the area
watertight_to_budget(rough, max_mb=5).save("rough.stl")     # decimate last
```

![A cube, a ball and a gyroid, plain and with the three patterns](../pr_images/texture_patterns.png)

The patterns are `"cube_corner"`, `"pyramid"` and `"octahedron"`. Give several tiers for a fine pattern on a coarse
one, and `sign=-1` to cut one in. Keep the period at 4 triangle edges or more (a warning tells), and the amplitude
well below half the thickness of a wall or half the width of a gap. In gaps, thin walls and inner corners the relief is
made lower, so that the sides don't pass through each other, and a warning tells when that took more than 5 % of it. A
few triangles can still cross at very sharp edges, which `closure_report` can't see. Decimate with
`watertight_to_budget`: PyVista's own `decimate` leaves about one textured mesh in seven open by a few edges.

### CDT Distance Field

The CDT (chamfer distance transform) produces a signed distance field that
enables multi-isovalue surface extraction:

```python
# Get the distance field as a PyVista volume
grid = model.render_cdt_grid(mc_stride=2)

# Extract surfaces at multiple distances from the boundary
contours = grid.contour([0.0, 0.5, 1.0], scalars='cdt_distance')
```

The `cdt_distance` values are in real units (mm, matching STL convention).

## Resolution and Memory

| voxel_size | Grid for r=5 sphere | Memory (packed) | Render time (Cython) |
|------------|---------------------|-----------------|---------------------|
| 0.5 | 20^3 | <1 KB | <1 ms |
| 0.1 | 100^3 | 122 KB | ~5 ms |
| 0.05 | 200^3 | 977 KB | ~30 ms |
| 0.01 | 1000^3 | 119 MB | ~1 s |

Start coarse (`voxel_size=0.5`) for rapid iteration. Increase resolution for final export.

## Next Steps

- [Geometry Catalog](geometry-catalog.md) -- all primitives and their parameters
- [Boolean Operations](boolean-operations.md) -- detailed guide with examples
- [Transforms](transforms.md) -- rotation, scaling, translation, composition
- [Performance Guide](performance-guide.md) -- memory management and Cython acceleration
