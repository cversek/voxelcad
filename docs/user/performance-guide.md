# Performance Guide

## Resolution Selection

`voxel_size` is the single biggest performance lever. Halving it multiplies memory by 8x and render time by ~8x.

| voxel_size | Grid (r=5 sphere) | Packed memory | Cython render |
|------------|-------------------|---------------|---------------|
| 1.0 | 10^3 | <1 KB | <1 ms |
| 0.5 | 20^3 | <1 KB | <1 ms |
| 0.1 | 100^3 | 122 KB | ~5 ms |
| 0.05 | 200^3 | 977 KB | ~30 ms |
| 0.01 | 1000^3 | 119 MB | ~1 s |
| 0.005 | 2000^3 | 954 MB | ~10 s |

The visual difference between resolutions:

```python
from voxelcad import Sphere

coarse = Sphere(r=5, voxel_size=1.0)
medium = Sphere(r=5, voxel_size=0.5)
fine = Sphere(r=5, voxel_size=0.1)
```

| voxel_size=1.0 | voxel_size=0.5 | voxel_size=0.1 |
|:--------------:|:--------------:|:--------------:|
| ![Coarse](_images/performance-guide/resolution-selection_0_coarse.png) | ![Medium](_images/performance-guide/resolution-selection_0_medium.png) | ![Fine](_images/performance-guide/resolution-selection_0_fine.png) |

Start coarse (`voxel_size=0.5`) for iteration. Increase for final export.

## Cython Acceleration

VoxelCAD includes Cython kernels that provide 10-60x speedups over the NumPy fallback. `pip install` compiles them. Check if they're active:

```python
import voxelcad.environment as ENV
status = ENV.kernel_status()
print(status['compiled'])       # True if the kernels are there and load
print(status['use_cython'])     # True if rendering uses them
print(status['build_command'])  # how to build them for this installation
```

Without them VoxelCAD warns on import and renders through NumPy; the default smoothing export needs them. See [Troubleshooting](troubleshooting.md#the-compiled-kernel-is-missing).

### Force NumPy Fallback

For debugging or comparison:

```python
import voxelcad.environment as ENV
ENV.use_cython = False
```

## Memory: Packed Storage

VoxelCAD stores voxel data as packed booleans (1 bit per voxel, 8 voxels per byte). This means:

- 1024^3 grid = 128 MB (not 1 GB as a bool array)
- Boolean operations on packed data use byte-level bitwise ops
- No unpacking needed for most operations

## Boolean Operation Speed

Performance depends on grid compatibility:

| Scenario | What happens | Relative speed |
|----------|-------------|----------------|
| Same grid (same voxel_size + bounds) | Byte-level `bitwise_or/and/xor` | ~1 ms |
| Compatible grid (same voxel_size) | Render to a common grid, then bitwise | ~10-100 ms |
| Different voxel_size | Full resampling + bitwise | ~100 ms - 1 s |

Keep operands at the same `voxel_size` to hit the fast path.

## Transform Performance

Transforms are lazy - they store a matrix, not a rendered result. The cost comes at render time:

- Primitives with Cython: geometry is evaluated directly in transformed coordinates (fast)
- Data-only models: nearest-neighbor resampling via Cython `resample_and_pack` kernel

Chaining multiple transforms has no extra cost. Ten chained transforms compose into one matrix multiplication.

## Large Model Tips

**Iterate at low resolution, export at high resolution:**

```python
from voxelcad import Sphere, Cube

def make_part(voxel_size):
    ball = Sphere(r=4, voxel_size=voxel_size)
    return ball - Cube(size=5, voxel_size=voxel_size, center=True)

model = make_part(voxel_size=0.5)  # fast preview
model.plot()

# Happy with the shape? Re-create at export resolution:
model = make_part(voxel_size=0.05)
model.export("output.stl")
```

**Monitor memory for large grids:**

At 0.005 voxel_size with a large bounding box, a single model can consume 1+ GB. A boolean needs three times that while it is rendered, two operands and the result, however many parts it is made of; a few times more if operands on the right are booleans themselves.

**Use same-grid operands when possible:**

If you're combining many shapes, construct them all with the same `voxel_size` and overlapping bounding boxes. The same-grid fast path avoids resampling entirely.

## OpenMP Parallelism

Cython kernels use OpenMP for parallel evaluation. Thread count defaults to the number of CPU cores. On Apple Silicon, VoxelCAD uses only performance cores (P-cores) for better throughput.

To check thread usage, look for the parallel kernel dispatch in verbose output when building:

```bash
python setup.py build_ext --inplace 2>&1 | grep -i openmp
```

If OpenMP isn't available, kernels run single-threaded - still much faster than NumPy.

## STL Export Pipeline

VoxelCAD uses a fully fused Cython pipeline for STL and mesh export. Both paths share the same conv+MC backend: surface-band skip, face-layer vertex deduplication, pthread conv/MC overlap, and auto-tuned thread partitioning.

### Two Export Paths

| | Fast Path (`method='auto'`) | Distance Field Path (`method='cdt'`) |
|---|---|---|
| **Input** | Packed binary bits | CDT signed distance field (int8) |
| **Smoothing** | Scaled {-1,+1} + Butterworth convolution | CDT distances + Butterworth convolution |
| **Isovalue** | 0.0; other values use the other path | Any value (offset surfaces) |
| **Speed** | Fastest | ~1.5-2x slower at 256+ |
| **Peak memory** | ~5 MB (streaming, no intermediate volumes) | SDF volume + ~5 MB streaming (see table below) |
| **Use case** | Everything; `mc_stride=1` for fits | Offset surfaces, chosen by itself; export without the compiled kernel |

The fast path streams directly from packed bits — peak memory is ~5 MB regardless of model size. The CDT path materializes the full signed distance field (int8, at stride resolution) before streaming it through the shared conv+MC backend. The `render_cdt_grid()` method additionally casts to float32, doubling the volume memory.

**For a fit use `mc_stride=1`, not `cdt`.** Distance between the faces of a cube of 0.2 mm voxels:

| Cube | `mc_stride=1` | `mc_stride=2` (default) | `mc_stride=2`, `method='cdt'` or `filter_first=False` |
|------|---------------|-------------------------|------------------------------------|
| 10.0 mm | 9.999 | 10.017 | 9.998 |
| 10.1 mm | 10.103 | 10.050 | 9.904 |
| 10.2 mm | 10.199 | 10.146 | 9.998 |

These are the numbers of a single cube, whose faces lie between two voxels. In a boolean all parts share one set of voxels, and a face can be up to half a voxel off, also at `mc_stride=1`.

### Export Performance (GyroidCube, stride=2, 16 cores)

| Resolution | Fast STL | CDT STL | Fast Mesh | CDT Mesh | CDT SDF memory |
|------------|----------|---------|-----------|----------|----------------|
| 128^3 | 20 ms | 24 ms | 26 ms | 27 ms | 0.3 MB (int8) |
| 256^3 | 86 ms | 242 ms | 139 ms | 241 ms | 2.2 MB (int8) |
| 384^3 | 205 ms | 535 ms | 659 ms | 1019 ms | 7.2 MB (int8) |
| 512^3 | 470 ms | 997 ms | 1074 ms | 1931 ms | 17 MB (int8) |

CDT SDF memory = `(ceil(res/stride) + 2)^3` bytes (int8). For `render_cdt_grid()`, double these values (float32 output). The fast path uses ~5 MB peak regardless of resolution.

At 128^3, the CDT path is essentially free. At larger scales, the overhead is primarily from conservative surface-band detection in the CDT path (all cells processed), not the CDT computation itself.

### Export Parameters

```python
from voxelcad import Sphere

model = Sphere(r=5, voxel_size=0.1)
model.export("output.stl",
    method='auto',        # 'auto', 'fast_smooth', or 'cdt'
    mc_stride=2,          # subsample factor (2 = half resolution MC)
    isovalue=0.0,         # move the surface inward, in mm; negative: outward
    lowpass_cutoff=0.25,  # Butterworth cutoff (cycles/voxel)
    lowpass_order=4,      # Butterworth filter order
    filter_first=True,    # smooth all voxels, then sample (thin walls)
    compute_normals=True, # include face normals in STL (default)
    exact=False,          # True: flat faces, sharp edges, round rims
)
```

`mc_stride=2` is the default and recommended for most use cases. It halves the MC grid resolution (8x fewer cells) while preserving surface quality thanks to the Butterworth low-pass filter whose cutoff (0.25 cycles/voxel) matches the stride-2 Nyquist frequency.

**Thin walls.** VoxelCAD smooths all voxels and then keeps every `mc_stride`-th sample, so a thin wall can still be lost. Thinnest wall or rod, in voxels, that came out in one piece in all 100 positions and tilts tried (`lowpass_cutoff=0.25`):

| `mc_stride` | Plate | Square rod | Round rod |
|-------------|-------|------------|-----------|
| 1 | 2 | 2 | 3 |
| 2 (default) | 2 | 3 | 4 |
| 3 | 3 | 5 | 5 |
| 4 | 4 | 6 | 6 |

In one piece is not yet the right thickness. Plan for walls of `mc_stride + 1` voxels and rods of `2 * mc_stride`, or use `mc_stride=1`. At the default stride a wall of 3 voxels keeps 91 % to 112 % of its volume. Rods come out thinner: upright ones of 3 voxels keep 18 % to 94 %, of 4 voxels 56 % to 94 %.

**Coarser strides.** At `mc_stride=3` and 4 the surface is in the right place but a little rough: its facets are off by 10 degrees at 4. A lower `lowpass_cutoff`, about `0.7 / mc_stride`, makes it smooth again (5 degrees), and thin walls and corners pay for it: a cube of 30 voxels then keeps 95 % of its volume, not 97 %.

**Narrow gaps.** Slots and holes close the same way. Narrowest gap, in voxels, that stayed open from end to end at all 30 positions and tilts tried:

| `mc_stride` | Slot | Round hole |
|-------------|------|------------|
| 1 | 2 | 2.5 |
| 2 (default) | 2 | 4 |
| 3 | 4 | 5 |
| 4 | 5 | 7 |

**`filter_first=False`** keeps every `mc_stride`-th voxel and smooths only those, as VoxelCAD did up to version 0.1. A wall can then fall between the samples:

```python
from voxelcad import GyroidCube

model = GyroidCube(10, lattice_param=0.3, thresh1=-0.5, thresh2=0.5, voxel_size=0.2)
model.export("as_in_0_1.stl", filter_first=False)
```

Worst and best case for flat walls and gaps at `mc_stride=2`, over 12 angles and 8 positions, in percent of the volume they should have:

| | Default | `filter_first=False` |
|---|---|---|
| Wall of 3 voxels | 91 to 112 | 26 to 135 |
| Gap of 3 voxels | 99 to 121 | 39 to 149 |

The default is no slower: 0.09 s against 0.24 s for a gyroid of 202 voxels a side on 2 threads, and 0.64 s with `mc_stride=1`. It needs 2 bytes of memory for each sample, about twice the packed voxels at `mc_stride=2`. `method='cdt'` always samples first, except for an offset surface.

A `ThinWallWarning` tells when a mesh holds less than half or more than one and a half times the volume of the filled voxels, or when filled voxels in one place have no mesh near them: many within one sample, or a few within three. The thin tip of a needle or of an edge under about 12 degrees can give the warning too, for it really is missing. A loose piece of fewer than 64 voxels, as a lattice has at the corners of its box, is left out in silence by the second rule. With `only_largest_component=True` it also tells when more than 3 % of the solid was left out although it is connected to the piece that was kept: the mesh lost a thin bridge. Bodies that are separate in the voxels as well are left out in silence.

A `ClosedGapWarning` tells the opposite, gaps that the mesh closed:

- slots and holes that filled up: many empty voxels in one place with only solid near them;
- channels that were sealed: hollows without a way out in the mesh, whose space is open to the outside in the voxels. A cavity made on purpose is closed in both, and gives no warning.

Both give the numbers, a place to look at, and what to do. Silence one of them with `warnings.simplefilter("ignore", voxelcad.ThinWallWarning)` or `voxelcad.ClosedGapWarning`. The checks take a few percent of the export time, and about 10 % for a part with a large closed cavity.

No warning does not mean that every detail is there. On a big solid the checks do not see:

- **low ribs, letters and logos**: at the default stride, strokes one or two voxels wide and up to four voxels high can vanish completely, and strokes up to three wide and six high can go missing in part. Export parts with fine raised or engraved detail at `mc_stride=1`, with strokes of at least 2 voxels;
- a thin wall that turns to lace or comes out much too thin;
- a fin one voxel thick on a big solid: scraps of it stay and count as mesh nearby. Of 40 fins lost at the default stride 15 gave a warning;
- a lost post of one to three voxels that is less than `8 * mc_stride` voxels high (16 at the default stride), and a lost rib or fin less than `4 * mc_stride` high;
- a plate of one or two voxels close above a big solid (2 to 5 voxels at the default stride), and a rim one voxel thick around one: the mesh of the solid counts as near;
- engraved lines and letters, and single round holes of one or two voxels, that fill up;
- **at `mc_stride=3` and above, most narrow slots and holes that fill up**: the slots and drilled holes tried reach 0.7 to 1.0 times the limit. At `mc_stride=4` a single hole of six voxels can fill up in silence;
- a channel that is blocked but still open at one end, or sealed hollows of less than one sampled cell altogether, `(mc_stride * voxel_size)^3` (32 voxels at `mc_stride=1`).

`render_surface_mesh()` samples every voxel by default (`mc_stride=1`), and `export()` every second one. With `target_reduction` that matters: for a gyroid of 400 voxels a side the first took 54 s and 4 GB, the second 10 s and 1.1 GB. Pass `mc_stride=2` to both.

For an offset surface (`isovalue` not 0) the part before the offset is checked, not the moved surface.

This warning is about walls the mesh lost. Whether a wall is thick enough to be made is another question: see [Manufacturing Checks](manufacturing-checks.md).

### Flat Faces and Sharp Edges

```python
from voxelcad import Cube, Cylinder

plate = Cube([40, 30, 6], voxel_size=0.5) - Cylinder(20, r=4, center=True, voxel_size=0.5).translate([20, 15, 3])
plate.export("plate.stl", exact=True)
```

A mesh made from voxels has round edges and faces that are a little uneven. `exact=True` makes the same mesh, and then moves it onto the shapes the part is made of. Faces come out flat, edges sharp and rims round:

![Four parts as before, with exact=True, and with exact=True at 1500 triangles](../pr_images/exact_shapes.png)

The picture has voxels of 0.5 mm, on parts of about 22 mm. The distance from the true surface to the mesh, in voxels, at `mc_stride=2` and three random placements each (p95: for 95 % of the surface it is less):

| | default, p95 | `exact=True`, p95 | default, largest | `exact=True`, largest |
|---|---|---|---|---|
| Box, 40 x 30 x 24 voxels | 0.51 | 0.00 | 1.4 | 0.00 |
| Tube, 36 voxels wide | 0.41 | 0.05 | 1.2 | 0.10 |
| Bracket with two holes | 0.61 | 0.03 | 1.6 | 0.42 |
| Gyroid, walls of 4 voxels | 0.75 | 0.10 | 2.7 | 0.91 |

- **Works with** all primitives, the gyroids, every transform and boolean, `target_reduction`, `only_largest_component`, 3MF, every `mc_stride` and `method`. `target_reduction` gets much further, for a flat face needs few triangles: the box is still right with 14 of its 5500.
- **Only shapes have an exact surface.** What came from an array or `from_mesh()` keeps its mesh, the rest of the part is still exact. If nothing in the part is a shape, it raises a `ValueError`. So does `isovalue`, which moves the surface off the shapes.
- **It brings nothing back.** A wall, slot or hole that the voxels lost stays lost, and is warned about as before.
- **Closed as before.** Where the shapes are finer than the samples, such as a wall of one voxel between two holes, the mesh keeps the place it had. There an edge can show a nick; a smaller `mc_stride` or `voxel_size` helps.
- Round faces are still made of flat triangles, about `mc_stride` voxels long. The tip of a cone stays blunt by a voxel or so.
- It takes 11 to 17 s and 1.3 to 1.6 GB for a million triangles, and up to 10 s for a small part whose detail is as fine as its samples. It runs on one core.

### CDT Distance Field

For advanced workflows, access the distance field directly:

```python
from voxelcad import Sphere
from voxelcad._kernels import compute_cdt_field

model = Sphere(r=5, voxel_size=0.1)
model.render_volume()

# Float32 distances in mm
cdt = compute_cdt_field(model.voxel_data, *model.grid.res_vector,
                        stride=2, voxel_size=model.grid.voxel_size_vector)

# Or as a PyVista volume for visualization
grid = model.render_cdt_grid(mc_stride=2)
contours = grid.contour([0.0, 0.5, 1.0], scalars='cdt_distance')
```
