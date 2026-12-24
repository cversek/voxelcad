# GPU Design

**None of this exists.** These are notes for a backend that evaluates shapes on a GPU.

Shapes are evaluated on the CPU, by [compiled loops](memory-model.md#one-pass-no-arrays-between) that run in parallel over the slices in z. At 1000 voxels a side that takes from tenths of a second to seconds. A GPU has thousands of cores for a loop whose steps don't depend on each other.

## Two Ways

| | OpenMP offloading | A library for each platform |
|---|---|---|
| How | The loops as C with `#pragma omp target teams distribute parallel for`, wrapped by Cython | A `_render_gpu()` beside `_render_cython()`, in CuPy (NVIDIA), MLX (Apple) or Taichi |
| For it | One source for CPU and GPU; `#ifdef _OPENMP` keeps the CPU path | Speed of the platform's own tools |
| Against it | Cython does not write `omp target`, so the loops have to move to `.c` files. Compilers differ: gcc offloads to NVIDIA through `nvptx`, NVIDIA's `nvc` is the most mature, Apple's clang has little. Metal is no target of OpenMP | A kernel for each platform to write and keep, and more dependencies |

OpenMP is the way to begin with on NVIDIA, since it keeps the code as it is; MLX is worth a look for Apple.

`render_on_grid()` would ask for the GPU before the kernel:

```python
if ENV.use_gpu and self._has_gpu_kernel():
    return self._render_gpu(grid, M4inv)
```

## What to Watch

- **Bits.** The CPU writes each slice from one thread, so no two threads touch a byte. With one thread for each voxel they would, and setting a bit has to be atomic (`atomicOr` in CUDA). One block of threads for each slice avoids that, but uses less of the hardware.
- **Transfers.** The mesh is made on the CPU. In a boolean of many shapes keep the volumes on the GPU until the last operation.
- **The gyroid's sines and cosines** depend on one axis each: compute them first and keep them in shared memory.

## What Must Not Change

1. The [packed format](storage-format.md): x fastest, highest bit first. Everything else reads it.
2. `M4inv`, the 4x4 matrix, as an argument.
3. The fallback: GPU, then kernel, then NumPy, with a warning at each step down.
4. The same voxels as on the CPU, tested by comparing the arrays.

## Open Questions

- Below which grid is the CPU faster, with launch and transfer counted? A guess is 128^3 to 256^3.
- Is it worth combining the volumes of a boolean on the GPU, or only evaluating the shapes?
- How much of `_fused_parallel.pyx` can move to C while its interface stays?
- Should `ENV.use_gpu` be on by itself when there is a GPU?
