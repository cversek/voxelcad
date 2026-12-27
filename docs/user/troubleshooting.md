# Troubleshooting

## Installation

### The compiled kernel is missing

`import voxelcad` warns that the compiled kernel is not available, or an export raises `RuntimeError: Scaled smoothing (...) needs VoxelCAD's compiled kernel`.

`pip install` compiles the kernel. If that fails, it installs VoxelCAD without it, and pip shows the reason only with `-v`. Ask VoxelCAD:

```python
import voxelcad

status = voxelcad.ENV.kernel_status()
print(status['compiled'])       # True if the kernel is there, loads and is up to date
print(status['reason'])         # why not: not built, out of date, or the import error
print(status['missing'])        # what a build needs and does not find
print(status['build_command'])  # the command for the way you installed it
```

The warning and the error show the same. Run the build command, then start Python again.

A kernel `built from another version of the source` is not used either. That happens after a `git pull`, an edit of a `.pyx` file, or a reinstall that could not compile. The same command replaces it.

In the output of the build command:

| Message | Fix |
|-------|-----|
| `no working C compiler` | Linux: `apt install gcc`; macOS: `xcode-select --install`. Check `CC` if you set it |
| `the compiler does not find Python.h` | Debian and Ubuntu: `apt install python3-dev` |
| `No module named 'Cython'` (or `numpy`), only with `setup.py build_ext` | `pip install Cython numpy setuptools` (in a uv environment `uv pip install ...`) |
| `must be valid exactly by one definition`, only with `setup.py build_ext` | setuptools is older than 77: `pip install -U setuptools` |
| `no working OpenMP, building a single-threaded kernel` | Works, but on one thread; `kernel_status()['openmp']` is then `False`. macOS: `brew install libomp`, then build again |

Until then rendering goes through NumPy and is [much slower](performance-guide.md#the-compiled-kernel), and smoothing works with `method='cdt'` only.

### "Cython kernel unavailable, falling back to NumPy"

Your code sets `ENV.use_cython = True` although the kernel is missing. See above.

## Memory and Time

### MemoryError: "This part takes ... voxels"

The voxels, or the export, would take more than half of the free memory, so nothing was computed. The message names a `voxel_size` that would fit. If the part is not that large, look for one that was made without `voxel_size`: it takes the default of 0.01, and the finest size counts for the whole boolean.

### Out of memory, or "Killed"

"Killed" without a Python traceback means that the operating system stopped the process. The check above looks at one part only, and estimates what its surface takes. Use a larger `voxel_size`, keep fewer large parts at once, or export with `mc_stride=2` and [without the options that need the whole mesh](exporting.md#time-and-memory).

### The export is slow

See [Time and Memory](exporting.md#time-and-memory). `mc_stride=1` takes four to ten times as long as the default, and `target_reduction` longer still.

## The Shape Is Wrong

<a id="thinwallwarning-on-export"></a>
<a id="closedgapwarning-on-export"></a>
### ThinWallWarning or ClosedGapWarning on export

The mesh lost a thin wall or closed a gap. Export with `mc_stride=1`, or follow the message. See [Warnings](exporting.md#warnings).

### A detail is missing and nothing warned

Low letters and ribs, narrow slots at coarse strides and a few other things [go unseen](exporting.md#what-the-checks-dont-see). Use `mc_stride=1` and at least 2 voxels for each stroke.

<a id="stl-file-is-empty-0-bytes-or-no-faces"></a>
### The part is empty

A warning says which of two causes it is:

- **"None of its voxels is filled."** A voxel is filled when its middle is inside the part, and a wall or rod thinner than a voxel can miss all of them. Use a `voxel_size` of half the thickness or less.
- **"The operations left none of them."** The shapes are fine, but a cut took everything away, or parts to intersect don't meet. Look where they are: `print(a.grid, b.grid)`. `Cube` and `Cylinder` start at the origin, unless made with `center=True`.

<a id="exported-mesh-has-staircase-artifacts"></a>
### The surface shows steps

Use a smaller `voxel_size`:

```python
from voxelcad import Sphere

Sphere(r=5, voxel_size=0.5).export("rough.stl")
Sphere(r=5, voxel_size=0.05).export("smooth.stl")
```

`plot()` shows the voxels themselves; `plot(mode="surf")` shows the surface that `export()` writes, if you give both the same options. An [imported part](importing.md#scale-and-turn-it-first) that was scaled up keeps its steps.

### Boolean result looks wrong

A warning tells when the voxel sizes of two parts are more than a factor of 2 apart. The finer one is used for all, which costs memory but loses nothing: see [Grid Matching](boolean-operations.md#grid-matching). For `~part`, see [Inversion](boolean-operations.md#inversion).

### Transform produces unexpected orientation

Transforms apply from left to right: see [Chaining](transforms.md#chaining).

## `plot()` shows nothing or crashes

| Problem | Fix |
|---------|-----|
| No display, as on a server | `model.export("out.stl")`, or `model.plot(off_screen=True, screenshot="out.png")` |
| EGL or VTK warnings on Linux | Usually harmless; `export VTK_SILENCE_GET_VOID_POINTER_WARNINGS=1` silences some |
