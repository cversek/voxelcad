# Memory Model

What rendering takes in memory, and why the loops look as they do.

## Peak

| | Bytes for each voxel | 1024^3 |
|---|---|---|
| The packed voxels of a part | 1/8 | 128 MB |
| Rendering a shape with the kernel | 1/8, the result alone | 128 MB |
| Rendering a boolean | 3/8: two operands and their result. 1/8 more for each level of booleans on the right | 384 MB |
| Rendering through NumPy | 9/8: a boolean array and the packed bits; for a boolean 11/8 | 1.2 GB |
| `plot()`, `render_volume_mesh()` | 2 for the grid, and far more for the mesh of cubes | over 2 GB |

`_check_fits` refuses a part before anything is allocated if this, or what the export adds (`VoxelModel._check_mesh_fits`), would take more than half of the free memory. That is what the system has left, or less under `ulimit -v` or in a container (`memory.py`). What an export takes: see [Time and Memory](../user/exporting.md#time-and-memory).

## One Pass, No Arrays Between

NumPy would compute coordinates, distances and comparisons each as an array of the whole grid. The kernels do it all for one voxel and set its bit:

```cython
for k in prange(rz, nogil=True, num_threads=n_threads, schedule='static', chunksize=each):
    for j in range(ry):
        for i in range(rx):
            if inside(x, y, z):
                set_bit(out, i + j * rx + k * slice_bits)
```

The NumPy path goes slice by slice in z (`VoxelGrid.iter_slices()`), so only two-dimensional arrays of coordinates are needed: about 10 for a ball and 20 for a wiggly gyroid, of 8 bytes for each voxel of a slice. The check leaves them out. The boolean array is made in packed order (`order='F'`); in the other order `ravel` would copy it.

## Threads

- Threads share out the slices in z, and each writes [its own bytes](storage-format.md#order). Where `rx * ry` is not a multiple of eight two slices share a byte, so `_slices_each()` gives each thread 2, 4 or 8 slices at a time: together those end with a byte.
- `_get_optimal_threads()` takes the performance cores that `super_utils` reports, or without that package every CPU. `voxelcad.threads.thread_limit()` reads `OMP_NUM_THREADS` and `OMP_THREAD_LIMIT` at each call, and no kernel takes more, whatever number it is given. A new loop must name its number of threads, from this function.
- The fused export smooths one slice while marching cubes works on the one before. `_share_export_threads()` divides the threads between the two. With a limit of one they take turns.

## Skipping

Without a transform the kernels leave out slices and rows that the shape does not reach. With one they can't: x, y and z are mixed.

The gyroid's sines and cosines depend on one axis each. Without a transform they are computed once for each axis, which leaves a few multiplications and additions for each voxel.

## Measuring

`TIMING_START(label)` and `TIMING_END(label)` from `voxelcad.debug` stand around the steps of rendering. They do nothing unless `super_utils` is installed and the log level is below WARNING: set `VOXELCAD_LOG_LEVEL=INFO` before starting Python.
