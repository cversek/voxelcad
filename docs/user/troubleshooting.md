# Troubleshooting

## Build and Installation

### The compiled kernel is missing

**Symptom**: `import voxelcad` warns that the compiled kernel is not available, or an export raises `RuntimeError: Scaled smoothing (...) needs VoxelCAD's compiled kernel`.

`pip install` compiles the kernel. If that fails, it installs VoxelCAD without it, and pip shows the reason only with `-v`. Ask VoxelCAD for the state:

```python
import voxelcad
status = voxelcad.ENV.kernel_status()
print(status['compiled'])       # True if the kernel is there, loads and is up to date
print(status['reason'])         # why not: not built, out of date, or the import error
print(status['missing'])        # what a build needs and does not find
print(status['build_command'])  # the command for the way you installed it
```

The warning and the error show the same. Run the build command, then start Python again.

A kernel that was `built from another version of the source` is not used either. This happens after a `git pull`, an edit of a `.pyx` file, or a reinstall that could not compile. The same command replaces it.

**Common causes** (in the output of the build command):

| Message | Fix |
|-------|-----|
| `no working C compiler` | Linux: `apt install gcc`; macOS: `xcode-select --install`. Check `CC` if you set it |
| `the compiler does not find Python.h` | Debian and Ubuntu: `apt install python3-dev` |
| `No module named 'Cython'` (or `numpy`), only with `setup.py build_ext` | `pip install Cython numpy setuptools` (in a uv environment `uv pip install ...`) |
| `no working OpenMP, building a single-threaded kernel` | Works, but on one thread. `voxelcad.ENV.kernel_status()["openmp"]` is then `False`. macOS: `brew install libomp`, then build again |

Without the kernel VoxelCAD renders through NumPy, 10-60x slower. Smoothing works with `method='cdt'` only, and `render_cdt_grid()` does not work.

### NumPy 2.0 deprecation warnings during build

Harmless. The build uses `NPY_NO_DEPRECATED_API` to suppress them. If you see them, the extensions still compiled correctly.

## Runtime Errors

### "Cython kernel unavailable, falling back to NumPy"

**RuntimeWarning** emitted when your code sets `ENV.use_cython = True` although the kernel is missing. See [The compiled kernel is missing](#the-compiled-kernel-is-missing).

### Out of memory / "Killed"

Bare "Killed" message (no Python traceback) means the OS terminated the process for memory exhaustion.

**Likely causes**:
- `voxel_size` too small for the model size
- Multiple large models in memory simultaneously
- A `voxel_size` left out on one part of a boolean: the finest size counts for all of it, and the default is 0.01

**Fix**: Increase `voxel_size`. A 1024^3 grid takes 128 MB packed; 2048^3 takes 1 GB.

### MemoryError: "This part takes ... voxels"

The voxels alone would take more than half of the memory that is free, so nothing was rendered. The message names a `voxel_size` that would fit. If the part is not that large, look for one that was made without `voxel_size`.

### ThinWallWarning on export

Part of the solid is missing from the mesh, most likely its thin walls: the default `mc_stride=2` keeps every second sample. Export with `mc_stride=1`. If that still warns, the walls are about one voxel thick or less; the message then names a `voxel_size` that is small enough. Without a warning, low ribs and letters can still be missing. See [Export Parameters](performance-guide.md#export-parameters).

### ClosedGapWarning on export

The mesh closed slots, holes or channels that are open in the voxels: they filled up, or lost their ends and stayed behind as hollows. A powder or resin could not get out of those. Export with `mc_stride=1`. With `filter_first=False` or `method='cdt'`, leaving those out may be enough, and makes a smaller file; the message gives the widths. If the warning stays at `mc_stride=1`, use the smaller `voxel_size` it names. Channels with necks thinner than a voxel, as between touching balls, need voxels that put two or three across the neck.

### "The part is empty ... None of its voxels is filled"

A voxel is filled when its middle is inside the part. A wall or rod thinner than a voxel can miss all of them. Use a `voxel_size` of half the thickness or less.

If the message says instead that the operations left none of the voxels, the shapes are fine but a cut took everything away, or parts to intersect don't meet. Check where they are: `print(a.grid, b.grid)`.

### `plot()` shows nothing or crashes

VoxelCAD uses PyVista for visualization. Common issues:

| Problem | Fix |
|---------|-----|
| No display (headless server) | Use `model.export("out.stl")` instead |
| `ModuleNotFoundError: pyvista` | `pip install pyvista` |
| EGL/VTK warnings on Linux | Usually harmless; suppress with `export VTK_SILENCE_GET_VOID_POINTER_WARNINGS=1` |

### Boolean result looks wrong

Check that operands use the same `voxel_size`:

```python
from voxelcad import Sphere, Cube

a = Sphere(r=5, voxel_size=0.1)
b = Cube(size=8, voxel_size=0.2)   # different!
result = a & b                      # all at 0.1, 8 times the voxels of 0.2
```

![Mismatched voxel_size result](_images/troubleshooting/boolean-result-looks-wrong_0_result.png)

When voxel sizes differ, the finer one is used for the whole result. Shapes lose nothing by that, but it costs memory and time: one part of 0.01 among parts of 0.2 makes 8000 times as many voxels. A warning tells when the sizes are more than a factor of 2 apart. Parts from `from_mesh()` keep the coarse steps they were made with.

### Transform produces unexpected orientation

Transform order matters. Operations apply left-to-right:

```python
from voxelcad import Cube

model = Cube(size=[4, 2, 1], voxel_size=0.1, center=True)

# Rotate THEN translate (rotate in place, then move):
model.rotate_z(45).translate([5, 0, 0])

# Translate THEN rotate (move, then orbit around origin):
model.translate([5, 0, 0]).rotate_z(45)
```

If the result isn't what you expected, reverse the operation order.

## STL Export

### Exported mesh has staircase artifacts

Voxel models are inherently blocky at low resolution. Decrease `voxel_size` for smoother surfaces:

```python
from voxelcad import Sphere

# Blocky
Sphere(r=5, voxel_size=0.5).export("rough.stl")

# Smooth
Sphere(r=5, voxel_size=0.05).export("smooth.stl")
```

### Export is slow

Mesh extraction uses marching cubes, which scales with grid volume. For a 1000^3 grid, expect a few seconds. The export itself (writing STL) is fast; it's the mesh generation that takes time.

### STL file is empty (0 bytes or no faces)

The model's bounding box might not contain any filled voxels. Check with:

```python
from voxelcad import Sphere, Cube

model = Sphere(r=5, voxel_size=0.1) & Cube(size=4, voxel_size=0.1)
model.render_volume()
print(model.voxel_data.any())  # should be True
model.plot()                   # visual check
```
