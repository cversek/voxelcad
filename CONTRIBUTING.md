# Contributing to VoxelCAD

## Setup

```bash
git clone <repo-url>
cd voxelcad
pip install -e ".[dev]"                  # compiles the kernels too
python setup.py build_ext --inplace      # again after each change to a .pyx file
python -m pytest tests/
```

## Development Workflow

1. Create a branch from `main`
2. Make changes
3. Run `python -m pytest tests/`; all tests must pass
4. If you changed rendering, run the [benchmarks](docs/developer/testing-strategy.md#benchmarks)
5. If you changed examples in the docs, run `make docs-images`, look at the pictures, and commit those that changed
6. Submit a pull request

## Code Style

- Follow existing patterns in the codebase
- Instrument render methods with `TIMING_START`/`TIMING_END` from `voxelcad.debug`
- Use packed boolean storage (`np.packbits(V.ravel(order='F'))`) for voxel data
- Return dicts (not tuples) from functions with multiple return values

## Adding a Primitive

See [Extension Guide](docs/developer/extension-guide.md) for the full walkthrough. Summary:

1. Subclass `VoxelModel`, call `self._set_box()` in `__init__`
2. Implement `_render_numpy()` and `_render_cython()`, which can call the first
3. Handle `M4inv` parameter for transform support
4. Export from `__init__.py`
5. Add tests and a doc example in `docs/user/geometry-catalog.md`

## Tests

```bash
python -m pytest tests/            # all
python -m pytest tests/ -k "name"  # filter
```

See [Testing](docs/developer/testing-strategy.md).

## Documentation

User docs are in `docs/user/`, developer docs in `docs/developer/`.

Code examples in markdown docs are automatically extracted and rendered to PNGs by `docs/tools/extract_examples.py`. After editing docs:

```bash
make docs-images
```

Images go to `docs/user/_images/{doc_stem}/{heading_slug}_{idx}_{var}.png` and are referenced with relative paths in the markdown.

## Reporting Issues

Open a GitHub issue with:

- What you expected
- What happened instead
- Steps to reproduce
- Python version, OS, and whether Cython extensions are compiled (`python -c "import voxelcad; print(voxelcad.ENV.kernel_status())"`)
