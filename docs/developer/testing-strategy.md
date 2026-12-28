# Testing

```bash
python -m pytest tests/                               # all
python -m pytest tests/test_primitives.py -v          # one file
python -m pytest tests/ -k "sphere"                   # by name
```

## Where Things Are Tested

| Subject | Files in `tests/` |
|---------|-------|
| Shapes, transforms | `test_primitives`, `test_transforms`, `test_edge_cases`, `test_gyroid_phi` |
| Voxel size and grid | `test_voxel_pitch` |
| Booleans | `test_csg_truth`, `test_lazy_csg`, `test_same_grid_boolean`, `test_query_planner`, `test_nested_csg_planning`, `test_csg_second_evaluator` |
| Packed bits; kernel against NumPy | `test_endian_regression`, `test_fallback_paths` |
| Export: options, place, faces, closed | `test_export`, `test_export_origin`, `test_export_face_position`, `test_closed_surface`, `test_filter_first`, `test_offset_surface`, `test_surface_cache` |
| Every export option with every shape, and with every other option | `test_options_by_parts`, `test_option_pairs` |
| Warnings about the mesh | `test_thin_wall_warning`, `test_far_voxels`, `test_closed_gap_warning` |
| Input that is refused, memory | `test_refused_input` |
| Compiled functions with empty, short or misshapen arrays | `test_odd_inputs` |
| Number of threads | `test_threads` |
| Import, 3MF | `test_from_mesh`, `test_read_3mf`, `test_mesh_3mf` |
| Decimation, texture | `test_mesh_repair`, `test_mesh_texture` |
| Manufacturing checks | `test_mfg*`, `test_lint*` |
| Build and stale kernels | `test_kernel_build` |
| Snippets and links of the docs, examples, benchmarks | `test_docs_snippets`, `test_examples`, `test_benchmarks` |

## Writing Tests

1. **Compare with something known**: a volume, a face at a place, the same thing computed another way. "Not empty" passes for nearly every fault.
2. **Test the kernel and NumPy** if your code has both. Set `ENV.use_cython` with `monkeypatch`, so that it is set back.
3. **Keep grids small.** The fixtures in `tests/conftest.py` (`cube32`, `sphere32`, `cylinder32`, `gyroid32`) have shapes of 32 voxels a side, in a grid of 34.
4. **Try several positions and tilts.** What an export loses depends on where a wall falls between the samples.
5. **A new shape or export option** goes into `PARTS` or `OPTIONS` of `test_options_by_parts.py`, which then crosses it with all the others. `VOXELCAD_ALL_PAIRS=1` tries each pair of options on each part, in three minutes.
6. **A new page of the docs** goes on the list `PAGES` in `test_docs_snippets.py`. Each Python snippet runs alone there, as pasted, and a thin-wall or closed-gap warning fails it.

The kernel and NumPy evaluate shapes with the same formulas, so their voxels should be equal. If about half of them differ, bits or axes are packed in the wrong order. If few do, all at the surface, look for a difference in rounding.

## Stray Reads in the Kernels

The loops in the `.pyx` files run without bounds checks. A read outside an array often does no harm that a test sees. The compiler's address checker reports each one, with its line. On Linux with gcc:

```bash
F="-fsanitize=address -g"
CFLAGS=$F LDFLAGS=$F python setup.py build_ext --inplace --force
export ASAN_OPTIONS=detect_leaks=0 PYTHONMALLOC=malloc
L="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libstdc++.so)"
LD_PRELOAD=$L python tests/test_odd_inputs.py
LD_PRELOAD=$L python -m pytest -s tests/ --ignore=tests/test_kernel_build.py
python setup.py build_ext --inplace --force     # the normal kernels again
```

Python ends at the first stray read. Without `-s` pytest swallows the report. Without libstdc++ in the list Python ends when matplotlib is imported. A new compiled function goes into the tables of `test_odd_inputs.py`. `VOXELCAD_BIG=1` adds grids of more than two billion samples, where 32-bit indices wrap around.

## Benchmarks

`make benchmark`, or `python benchmarks/run_benchmarks.py` with `--size small` (64^3, the default), `medium` (256^3) or `large` (1024^3). `--output` writes a JSON file. A new one is a subclass of `BenchmarkBase` in `benchmarks/base.py`, named in the list of `run_benchmarks.py`.
