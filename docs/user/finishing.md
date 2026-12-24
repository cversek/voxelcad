# Finishing a Mesh

`render_surface_mesh()` gives the surface of a part as a PyVista mesh. Here is what can be done with it before it is written: add a texture, remove triangles, and check that it is closed. Do it in this order; decimation comes last.

<a id="a-closed-mesh-under-a-size-limit"></a>
## Fewer Triangles

An STL file takes 50 bytes for each triangle, and print services cap the size. `watertight_to_budget` removes triangles down to a limit and returns only a closed mesh that kept its volume and its pieces:

```python
from voxelcad import GyroidCube
from voxelcad.mesh_repair import closure_report, watertight_to_budget

part = GyroidCube(10, lattice_param=0.3, thresh1=-0.5, thresh2=0.5, voxel_size=0.2)
mesh = watertight_to_budget(part, max_mb=0.5)      # or target_tris=10000
print(closure_report(mesh))
# {'n_points': 4961, 'n_faces': 9998, 'open_edges': 0, 'nonmanifold_edges': 0, 'watertight': True}
mesh.save("part.stl")
```

If it finds no such mesh it raises a `BudgetError` that says what came out.

| | Limit | What it promises |
|---|---|---|
| `watertight_to_budget(part_or_mesh, max_mb=...)` | File size or triangles | Closed, the volume within 2 %, the same number of pieces and cavities; or an error |
| `voxelcad.mfg.fit_to_byte_budget(mesh, max_mb)` | File size | The same, in short |
| `export("part.stl", target_reduction=0.9)` | A share of the triangles | Closed; a warning if the volume changed by more than 5 % or too many triangles are left |
| `voxelcad.mesh_repair.decimate(mesh, 0.9)` | A share of the triangles | Closed |

A mesh read back from an STL file works too. Sizes are in MB of 1,000,000 bytes.

- **Every piece, cavity and hole keeps a few triangles**, so a part of many crumbs cannot get very small.
- **Mind the stride.** `watertight_to_budget(part)` starts from `render_surface_mesh()`, which keeps every sample (`mc_stride=1`), and `export()` from every second one. Reducing a gyroid of 400 voxels a side to a tenth took 50 s and 4 GB the first way, 10 to 18 s and 1.1 GB the second. Pass `mc_stride=2` to either for speed, or 1 for [thin walls](exporting.md#thin-walls-and-narrow-gaps).
- **Don't use a coarser stride to get fewer triangles.** For the same number, a decimated mesh is closer to the part.
- **Triangles don't come to pass through each other.** Where a reduction would do that, the mesh stays finer. So a strong one can leave more triangles than asked for, and a warning says so.
- **PyVista's own `mesh.decimate()` opens some meshes**, most of all lattices whose walls are hardly a sample thick, and about one textured mesh in seven. The functions above cannot, with the [compiled kernel](troubleshooting.md#the-compiled-kernel-is-missing). Without it they use PyVista's, and `pip install pymeshfix` adds a repair that `watertight_to_budget` tries on what comes out open.

## Is the Mesh Closed?

`closure_report(mesh)` counts the edges that keep a mesh from being closed: `open_edges` border a hole, `nonmanifold_edges` have three triangles or more. A mesh from `render_surface_mesh()` is closed.

It does not see which way the triangles face, nor surfaces that pass through each other. `lint` does: see [A Vendor's Rules](manufacturing-checks.md#a-vendors-rules).

Write a mesh with:

| | |
|---|---|
| `mesh.save("part.stl")` | Right for a closed mesh |
| `voxelcad.mesh_repair.save_stl(mesh, "part.stl")` | Right for any. PyVista's `save` can turn patches over next to an edge with more than two triangles |
| `voxelcad.mesh_3mf.save_3mf(mesh, "part.3mf")` | [3MF](exporting.md#file-formats). Warns when the mesh is not closed |

## Surface Texture

`displace_texture` moves the points of a finished mesh along its normals, by a pattern of flat facets. It adds and removes no triangles, so a closed mesh stays closed. A union with small solids seldom comes out clean.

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

The patterns are `"cube_corner"`, `"pyramid"` and `"octahedron"`. Several tiers put a fine pattern on a coarse one, and `Tier(..., sign=-1)` cuts one in.

- **Period**: 4 triangle edges or more; a warning tells when it is less. A triangle edge is about `mc_stride` voxels long.
- **Amplitude**: well below half the thickness of a wall and half the width of a gap.
- **Gaps, thin walls and inner corners**: the relief is made lower there, so that the sides don't pass through each other, and a warning tells when that took more than 5 % of it. A few triangles can still cross at very sharp edges, in a mesh that is closed all the same, so `closure_report` can't see them.
