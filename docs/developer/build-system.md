# Build System

## Overview

VoxelCAD uses a split build configuration:

- `pyproject.toml` — package metadata, dependencies, version
- `setup.py` — Cython extension compilation only
- `Makefile` — developer workflow targets

## pyproject.toml

Standard PEP 621 metadata with setuptools backend:

```toml
[build-system]
requires = ["setuptools>=68.0", "Cython>=3.0", "numpy>=2.0"]
build-backend = "setuptools.build_meta"

[project]
name = "voxelcad"
dynamic = ["version"]
```

**Version** is single-sourced: defined in `src/voxelcad/__init__.py` as `__version__`, read by setuptools via `[tool.setuptools.dynamic]`.

**Dependencies**:

| Group | Contents | Install |
|-------|----------|---------|
| core | numpy, matplotlib, psutil, pyvista, scipy | `pip install -e .` |
| viz | pyvista, vtk, scipy | `pip install -e ".[viz]"` |
| dev | pytest, cython, setuptools, pyvista | `pip install -e ".[dev]"` |

## setup.py

Exists solely for the Cython extensions. `ext_modules` is always declared, so every real build compiles them: `pip install .`, `pip install -e .`, a wheel, and `python setup.py build_ext --inplace`.

numpy, Cython and the compiler are looked for inside the `build_ext` command, not at the top of the file. Metadata and sdist commands run `setup.py` too, and work without any of them. pip gets Cython and numpy from `build-system.requires`. That asks for numpy 2: a kernel built against it also runs on numpy 1.x, while one built against 1.x does not load on 2.

What happens when the kernel cannot be compiled depends on who asked:

| Command | No compiler, Cython or numpy |
|---------|------------------------------|
| `pip install` | Installs without the kernel. The reason is a warning in the build output, which pip shows only with `-v`; `import voxelcad` warns |
| `python setup.py build_ext` | Fails |

pip builds always compile anew. `build_ext` skips a kernel that carries the stamp of its source (see below); add `--force` after changing the compiler, numpy or OpenMP.

### Source Stamp

A kernel is used only with the source it was compiled from. The build compiles a copy of the `.pyx` with a line added that sets `SOURCE_STAMP`, a hash of the source. The import compares it with the `.pyx` next to the kernel, which is installed along, and refuses a kernel with another stamp or none. There is no number to raise, and line endings do not count. Where the `.pyx` is not there, any stamp will do.

The stamp covers the `.pyx` alone, not the compiler, its flags, or the version of numpy or Cython.

### OpenMP Detection

`get_openmp_flags()` detects the platform and returns appropriate compiler/linker flags:

| Platform | Compiler | OpenMP flags | Requirement |
|----------|----------|-------------|-------------|
| macOS | Apple clang | `-Xpreprocessor -fopenmp` | `brew install libomp` |
| Linux | gcc | `-fopenmp` | gcc with OpenMP (usually default) |

The flags are tried on a small program first. If that fails, the kernel is built without them and runs single-threaded.

### Cython Extensions

Every `.pyx` file in `src/voxelcad/_kernels/` becomes an extension module of the same name. At present there is one, `voxelcad._kernels._fused_parallel`.

Compiler flags: `-O3` plus platform OpenMP flags.

The `_kernels/__init__.py` first checks that there is a kernel for each `.pyx` and that its stamp fits, then imports all kernel functions at once. If any kernel or function is missing or out of date, all are set to `None`, `CYTHON_AVAILABLE` is False and `KERNEL_IMPORT_ERROR` names the kernels at fault, with the reason. Primitive classes check for `None` before calling the Cython path.

### Missing Kernel at Run Time

`_kernels/_build_help.py` finds out how the running copy was installed (from pip's `direct_url.json`), the build command for it (with uv in an environment without pip), and what is missing. `ENV.kernel_status()` returns this for users. Code that has no fallback raises `_kernels.kernel_error("What needs it")`.

## Makefile

```bash
make help         # list all targets
make              # pull + install + build (default)
make build        # compile Cython extensions
make install      # editable install with [dev] deps
make test         # pytest tests/
make benchmark    # pytest benchmarks/
make docs-images  # regenerate doc example PNGs
make clean        # remove build artifacts and .so files
```

## Adding a New Cython Kernel

1. Add your function to `_fused_parallel.pyx`, or to a new `.pyx` file beside it; `setup.py` finds that by itself
2. Add it in `_kernels/__init__.py`: to the import (inside the `try`), and as `None` to the `except` branch
3. Run `make build` to compile
4. Reference the function in your primitive's `_render_cython()` method

The kernel should accept `M4inv=None` as a keyword argument for transform support. Use `long long` (not `int`) for index computations — grids above 1024^3 overflow 32-bit indices.
