# Performance Guide

What a part costs in time and memory, and what to do when it is too much. What the export costs is under [Time and Memory](exporting.md#time-and-memory) of the export page.

## Resolution Selection

`voxel_size` decides nearly everything. Halving it makes eight times as many voxels: eight times the memory, and about eight times the time.

| `voxel_size` | Grid of `Sphere(r=5)` | Memory | Time to render |
|------------|-------------------|---------------|---------------|
| 0.5 | 22^3 | 1 KB | under 1 ms |
| 0.1 | 102^3 | 130 KB | 1 ms |
| 0.05 | 202^3 | 1 MB | 3 ms |
| 0.02 | 502^3 | 16 MB | 20 ms |
| 0.01 (what you get without `voxel_size`) | 1002^3 | 126 MB | 0.1 s |

Measured on a busy machine with 32 CPUs, so read the times as rough. A gyroid takes about twice as long as a ball.

```python
from voxelcad import Sphere

coarse = Sphere(r=5, voxel_size=1.0)
medium = Sphere(r=5, voxel_size=0.5)
fine = Sphere(r=5, voxel_size=0.1)
```

| voxel_size=1.0 | voxel_size=0.5 | voxel_size=0.1 |
|:--------------:|:--------------:|:--------------:|
| ![Coarse](_images/performance-guide/resolution-selection_0_coarse.png) | ![Medium](_images/performance-guide/resolution-selection_0_medium.png) | ![Fine](_images/performance-guide/resolution-selection_0_fine.png) |

**Which one to choose:**

- To begin with, a hundredth of the part's longest side.
- For the export, 3 voxels or more across the thinnest wall and 4 across the thinnest rod: see [Thin Walls and Narrow Gaps](exporting.md#thin-walls-and-narrow-gaps).
- To measure wall thickness, a sixth of the thinnest wall allowed: see [Manufacturing Checks](manufacturing-checks.md#wall-thickness).
- For the size that the part has in the end: [scaling](transforms.md#scale-caveats) keeps the size of the voxels.

Make `voxel_size` an argument, and try the shape on coarse voxels first:

```python
from voxelcad import Sphere, Cube

def make_part(voxel_size):
    ball = Sphere(r=4, voxel_size=voxel_size)
    return ball - Cube(size=5, voxel_size=voxel_size, center=True)

make_part(voxel_size=0.5).plot()                 # fast preview
make_part(voxel_size=0.05).export("output.stl")
```

Or set it once for all parts that follow, with `voxelcad.ENV.voxel_size = 0.1`.

When a part is not a whole number of voxels long, the count is rounded up and the voxels are made slightly smaller, so the part keeps its size. `part.grid.voxel_size_vector` holds the real size.

<a id="memory-packed-storage"></a>
## Memory

A voxel takes one bit, so a grid of 1024^3 takes 128 MB and one of 2048^3 takes 1 GB.

- A boolean needs three times that while it is rendered, two operands and the result, however many parts it is made of; a few times more if operands on the right are booleans themselves.
- A part is refused with a `MemoryError` if rendering it, or the export, would take more than half of the free memory. That is told before anything is computed, and the message names a `voxel_size` that would fit. Limits on the process (`ulimit -v`) and on a Linux container count too.
- One part with small voxels makes the whole boolean fine: see [Grid Matching](boolean-operations.md#grid-matching).

<a id="boolean-operation-speed"></a>
<a id="transform-performance"></a>
<a id="large-model-tips"></a>
## Booleans and Transforms

Both are put off until the result is needed, and then each shape is evaluated once, only where it is. A plate with 300 holes takes about 0.5 s.

- Chained transforms become one matrix. Ten cost as much as one.
- The combination itself is quick; evaluating the shapes takes the time. Two parts that are rendered already and have the same grid are combined at once: 0.4 ms at 200^3.
- `p = p | p.translate(d)`, repeated, doubles the number of shapes each time, and each is evaluated.
- The grid of a boolean is as large as its result can be. Two small parts far apart make a large grid.

<a id="cython-acceleration"></a>
<a id="openmp-parallelism"></a>
## The Compiled Kernel

VoxelCAD renders and exports with compiled Cython code, which `pip install` builds. Without it rendering goes through NumPy: 3 to 30 times slower for a ball and up to 150 for a gyroid on 32 CPUs, the more the finer the voxels, and with a little over one byte for each voxel in place of a bit. The default export does not work without it. To see whether it is in use:

```python
import voxelcad

status = voxelcad.ENV.kernel_status()
print(status['compiled'], status['use_cython'], status['openmp'])
```

If the first is not `True`, see [Troubleshooting](troubleshooting.md#the-compiled-kernel-is-missing). `voxelcad.ENV.use_cython = False` renders through NumPy for comparison.

**Threads.** The kernel takes as many threads as the system has CPUs. To leave some to others, set `OMP_NUM_THREADS` to the most that may run at once:

```bash
OMP_NUM_THREADS=4 python part.py
```

In Python `os.environ['OMP_NUM_THREADS'] = '4'` does the same, for all that is computed after it. If `OMP_THREAD_LIMIT` is set too, the lower one counts. Voxels and meshes are the same with any number of threads. With the `super_utils` package installed the kernel takes the performance cores only, which is faster on Apple Silicon.

<a id="stl-export-pipeline"></a>
<a id="export-parameters"></a>
<a id="two-export-paths"></a>
<a id="cdt-distance-field"></a>
<a id="export-performance-gyroidcube-stride2-16-cores"></a>
## Export

Moved to a page of its own: [Exporting](exporting.md), with the [options](exporting.md#options), [thin walls and narrow gaps](exporting.md#thin-walls-and-narrow-gaps), the [warnings](exporting.md#warnings) and [what they don't see](exporting.md#what-the-checks-dont-see).
