# Evaluation

How a part becomes voxels. Everything is put off until `render_volume()` is called, by hand or by `plot()` and `export()`; the result is kept in `voxel_data`.

## The Classes

| Class | What it is | How it renders |
|-------|------------|----------------|
| `Sphere`, `Cube`, ... | A shape | By its formula |
| `TransformedModel` | A part and a matrix | Renders its source with the matrix |
| `CSGModel` | A boolean of two parts | Renders all shapes in the tree on one grid and combines the bytes: see [Query Planner](query-planner.md) |
| `VoxelModel` | An array, or a mesh made into voxels | Looks up the nearest voxel |

All go through one method, `render_on_grid(grid, M4inv=None)`, which returns packed voxels for any grid. It calls `_render_cython` or, with `ENV.use_cython` off, `_render_numpy`. If the part is rendered already and the grid is its own, it returns what is there.

```
a | b
  |
  +-- both rendered, on the same grid?
  |      yes: combine the bytes at once
  |      no:  wait for render_volume()
  |             +-- list the shapes, take the grid of the result
  |             +-- render each shape where it is, when its turn comes
  |             +-- combine byte by byte
  |
  the result is a CSGModel either way
```

Two parts are on the same grid when they have the same number of voxels and their limits agree within a thousandth of a voxel, wherever the parts are (`VoxelGrid.same_grid`).

What takes the time is evaluating the shapes. At 502 voxels a side, combining takes a few ms and rendering a ball or a gyroid 20 to 40 ms on 32 CPUs, 0.1 to 0.3 s on one.

<a id="transform-composition"></a>
## Transforms

A transform is a 4x4 matrix `M4`, kept with its inverse `M4inv`. Rendering needs the inverse: for each voxel of the target it asks where that place was in the untransformed shape, and evaluates the formula there.

```cython
xp = M4inv[0,0]*x + M4inv[0,1]*y + M4inv[0,2]*z + M4inv[0,3]
yp = M4inv[1,0]*x + M4inv[1,1]*y + M4inv[1,2]*z + M4inv[1,3]
zp = M4inv[2,0]*x + M4inv[2,1]*y + M4inv[2,2]*z + M4inv[2,3]
if xp*xp + yp*yp + zp*zp <= r_sq:
    set_bit(out, lin_idx)
```

So every voxel is evaluated once and there are no holes, as there would be if filled voxels were moved. A chain of transforms is one matrix. A transform of a `CSGModel` goes to each of its shapes; only parts that are voxels themselves are looked up, and get coarser.

## From Voxels to a Mesh

`render_surface_mesh()` and `export()` take the packed voxels and:

1. smooth them, +1 inside and -1 outside, with a Butterworth low-pass of 7 x 7 x 7 weights, and keep every `mc_stride`-th result as `int8`;
2. draw the surface through zero by marching cubes, with Lewiner's tables;
3. count meanwhile what the mesh lost or closed, for the [warnings](../user/exporting.md#warnings) (`mesh_check.py`).

`export()` to STL writes the triangles as they come (`fused_stl_export`), the mesh keeps them (`fused_mesh_export`). Both skip cells that no surface is near. An offset surface is made in two steps: the part's own surface, then a field of true distances to it (`offset.py`).

`method='cdt'` smooths a distance field of the samples instead of +1 and -1. Its places in the code are the same.
