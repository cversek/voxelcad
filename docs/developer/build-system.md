# Build System

```bash
pip install -e ".[dev]"                  # compiles the kernels too
python setup.py build_ext --inplace      # again after each change to a .pyx file
```

| File | Holds |
|------|-------|
| `pyproject.toml` | Name, dependencies, the version by way of `__version__` in `src/voxelcad/__init__.py` |
| `setup.py` | How the kernels are compiled, nothing else |
| `Makefile` | Shortcuts for the maintainers: `make help`. **`make install` and `make build` first switch to and pull the branch `BRANCH`**; use the commands above to stay on yours |

numpy, matplotlib, psutil, PyVista and SciPy are installed with VoxelCAD. The extra `dev` adds pytest, Cython and setuptools.

## When the Kernels Cannot Be Compiled

numpy, Cython and the compiler are looked for only when something is built, not when pip asks for metadata. What happens without them depends on who asked:

| Command | No compiler, Cython or numpy |
|---------|------------------------------|
| `pip install` | Installs without the kernels. The reason is a warning in the build output, which pip shows only with `-v`; `import voxelcad` warns |
| `python setup.py build_ext` | Fails |

pip fetches Cython and numpy 2 for the build. A kernel built against numpy 2 also runs on 1.x; one built against 1.x does not load on 2.

pip always compiles anew. `build_ext` skips a kernel that carries the stamp of its source; add `--force` after changing the compiler, numpy or OpenMP.

## Source Stamp

A kernel is used only with the source that it was compiled from. The build compiles a copy of the `.pyx` with a line added that sets `SOURCE_STAMP`, a hash of the source. The import compares it with the `.pyx` next to the kernel, which is installed along, and refuses a kernel with another stamp or none. There is no number to raise, and line endings do not count. Where the `.pyx` is not there, any stamp will do.

The stamp covers the `.pyx` alone, not the compiler, its flags, or the version of numpy or Cython.

## OpenMP

| Platform | Flags | Needs |
|----------|-------|-------|
| macOS | `-Xpreprocessor -fopenmp` | `brew install libomp` |
| Linux | `-fopenmp` | gcc, or clang with libomp |

The flags are tried on a small program first. If that fails, the kernel is built without them and runs on one thread. All else is compiled with `-O3`. Warnings about numpy's deprecated API are harmless.

## How the Kernels Are Loaded

Every `.pyx` file in `src/voxelcad/_kernels/` becomes a module of the same name: `_fused_parallel` evaluates, smooths and meshes, `_decimate` removes triangles.

`_kernels/__init__.py` checks each stamp and imports all functions at once. If any is missing or out of date, all are `None`, `CYTHON_AVAILABLE` is False and `KERNEL_IMPORT_ERROR` says why. Code that has a fallback checks for `None`; code that has none raises `_kernels.kernel_error("What needs it")`.

`_kernels/_build_help.py` finds out how the running copy was installed, the command that builds it, and what is missing. Users see that through `ENV.kernel_status()`.

<a id="adding-a-new-cython-kernel"></a>
## Adding a Kernel

1. Write the function in `_fused_parallel.pyx`, or in a new `.pyx` file beside it; `setup.py` finds that by itself.
2. Name it in `_kernels/__init__.py` twice: in the import, and as `None` in the `except` branch.
3. Build.
4. Call it from `_render_cython()` of the shape: see [Extension Guide](extension-guide.md#a-kernel).

A kernel for a shape takes `M4inv=None`. Use `long long` for indices: above 1290^3 voxels they overflow 32 bits without a word. Read [Memory Model](../architecture/memory-model.md) for how the loops run in parallel.
