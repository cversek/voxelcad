# Importing Meshes and Arrays

## Start from an Existing Part

`VoxelModel.from_mesh` turns a closed surface into voxels: an STL, PLY, OBJ or 3MF file, or a PyVista mesh. The result combines with everything else.

```python
import pyvista as pv
from voxelcad import Cylinder, VoxelModel

pv.Box((-2, 2, -2, 2, -1, 1)).triangulate().save("plate.stl")   # any closed part
plate = VoxelModel.from_mesh("plate.stl", voxel_size=0.05)
drilled = plate - Cylinder(h=4, r=1, voxel_size=0.05, center=True)
drilled.export("drilled.3mf")
```

- **Unit.** An STL file has none and is taken as millimetres. A 3MF file states its own.
- **Detail.** A voxel is filled when its middle is inside. Detail finer than a voxel is lost, and a sharp edge comes back a little round. [`exact=True`](exporting.md#exact-faces) helps only what you add: a new hole comes out exact, the imported faces stay as they are.
- **Holes.** A surface with holes in it is refused; [`closure_report`](finishing.md#is-the-mesh-closed) counts them.
- **Cavities** stay empty, and solids that overlap become one.
- **3MF.** Placements and assemblies are applied. Colors, materials and extensions are passed over, and a file that keeps a part in another file of the package is refused. `voxelcad.mesh_3mf.read_3mf` gives the mesh itself.

## Scale and Turn It First

An imported part is voxels and no shape. When it is turned, scaled or put on finer voxels, the nearest voxel is looked up, so its steps stay as large as they were made. Scaled up by more than 1.5 they show, and a warning says so. Do it on the mesh instead:

```python
import pyvista as pv
from voxelcad import VoxelModel

mesh = pv.Cone(height=2, radius=1, resolution=60).triangulate()
large = VoxelModel.from_mesh(mesh.scale(5).rotate_z(30), voxel_size=0.1)
```

## Text

Letters come from a font by way of a mesh. See [Text and Other Outlines](geometry-catalog.md#text-and-other-outlines).

## Start from an Array

A 3D boolean array becomes a part together with a grid that says where it lies:

```python
import numpy as np
from voxelcad import VoxelModel
from voxelcad.voxel_grid import VoxelGrid

filled = np.zeros((40, 40, 20), dtype=bool)
filled[5:35, 5:35, 5:15] = True
part = VoxelModel(grid=VoxelGrid((0, 4), (0, 4), (0, 2), 0.1), voxel_data=filled)
part.export("block.stl")
```

The shape has to fit the grid, and the array has to be boolean: for measured data give `data > level`. To change a part voxel by voxel, take both from it: `part.grid` and `part._unpack_volume()`.
