# Changelog

All notable changes to VoxelCAD will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

Coming from 0.1.0, read the first two sections. They say what makes your parts come out differently, and what your code may trip over.

### Your parts change

Where meshes lie:

- Exported meshes are in the coordinates of the part. A part moved to (10, 20, 30) was written near (0, 0, 0). If your code moved meshes back, take that out; `voxelcad.EXPORT_FRAME == "world"` tells the new versions from the old.
- Meshes were also displaced along +x, +y and +z by `mc_stride - 0.5` voxels (-0.5 voxel at `mc_stride=1`), and a face next to the grid border was up to half a strided cell too far out. A face now lies within 0.2 voxel of its place at `mc_stride=1` and 0.4 at the default 2.

What the default export keeps:

- **Thin walls survive the default export, and every default mesh changes a little.** With `mc_stride` above 1, `export()` and `render_surface_mesh()` smooth all voxels and then keep every `mc_stride`-th; they used to smooth only those kept. At the default stride a flat wall of 3 voxels keeps 91 % of its volume at worst, against 26 %, and the export takes no longer. Typical parts come out slightly smaller: the median wall of 6 voxels keeps 98 %, not 100 %. `filter_first=False` brings the old order back. `method='cdt'` still samples first.
- Without the old displacement, some thin parts vanish or shrink that it used to thicken: a plate of one voxel at the default stride, or with `filter_first=False` one of two or three. They need `mc_stride=1` or smaller voxels.
- The surface is closed where solid corners touch, so gaps of about one voxel can close as well. A fine gyroid at coarse voxels can come out with sealed hollows. Use voxels that put several across the narrowest channel.
- `target_reduction` works in `export()`. It was ignored for the default export, which wrote the full mesh. A call that passes it now takes about ten times as long, since the mesh is made and reduced in memory.
- `lowpass_cutoff=0` is no filter, as documented. A cube of 216 mm^3 came out as 80.
- `only_largest_component=True` keeps the cavities of the largest piece. It dropped them, and a hollow part came out solid. The largest is the one that encloses the most volume now, not the one with the most triangles.
- `isovalue` moves the surface by that many mm. An offset of 1 mm moved it by 0.01.

What the voxels are:

- A boolean on the right side of another is no longer dropped: `(a | b) | (c & d)` gave `c`, without the cut by `d` ([#3](https://github.com/cversek/voxelcad/issues/3)).
- Parts that don't meet intersect to nothing.
- A transform of a boolean goes to the parts it is made of, and gives a boolean: `(a - b).scale(10)` is `a.scale(10) - b.scale(10)`. It looked up the voxels of the result, and a hole of 30 mm radius came out between 28.9 and 31.3; now between 29.8 and 30.2. Only parts that are voxels themselves, from `from_mesh()` or an array, are still looked up, and a warning tells when they are scaled up by more than 1.5.
- `~part` is empty for a `Cube`. It counted the voxel of room around the part as part of its box, and `~Cube(5)` was a crust of 32.5 mm^3. An array has no other box than its grid, and `~` of one is unchanged.
- A part whose size is not a whole number of voxels keeps its size. It came out up to one voxel too large on the far side of each axis. Its voxels are slightly smaller than the requested `voxel_size`, and meshes are drawn with that real size.
- A part of a whole number of voxels no longer gets one more on each axis. It did at 0.35, 0.7 and 0.9 mm nearly always, since the voxel size is kept in single precision: a 2.1 mm cube of 0.7 mm voxels came out 17 % too large at `mc_stride=1`.
- With three different voxel sizes, a part keeps its size too. The room around it was one voxel of the x axis on every axis, and a cube of 4 mm with `voxel_size=(0.1, 0.2, 0.05)` came out 4.2 mm wide in y.
- Voxels that you put into `voxel_data` of a shape are the part in transforms and booleans as well. `edited.translate(...)` and `edited | other` gave the shape as it was before.
- An array or an imported mesh that is filled up to the edge of its grid keeps its size when it is turned or combined. With the compiled kernel it grew by up to a voxel towards low x, y and z: a block of 8 mm^3 came out as 12.2. And an array of one layer came out 1 mm thick, whatever its voxel size.
- `phi` moves the pattern of `WigglyGyroidCube` and `HyperWigglyGyroidCube`, as it does for `GyroidCube`. It had no effect there. With the default of 0 the parts stay the same.

### Your code may break

- `export()` refuses an option that it does not have.
- What gave a wrong part without a word is refused, with the reason: an array that does not fit its grid, or that is not boolean, for `VoxelModel`; an `isovalue` of nan; a `target_reduction` that is not a share (75 wrote an empty file); an `mc_stride` below 1.
- `Cube(10, True)` and `Cube(40, 30, 20)` are refused, with a hint: the second number is `voxel_size`. So are a `center` that is not True or False, and a `voxel_size` larger than the whole part; more than half of it draws a warning.
- Sizes, factors and axes that make no sense raise a `ValueError` or `TypeError` that says what is expected. It was an `AssertionError` without a word, an error in the export later, or an empty part for a size of 0.
- A gyroid with nothing between its thresholds, `thresh1 >= thresh2`, is refused. The part was empty, and the docs had the two the wrong way round.
- A part is refused with a `MemoryError` before anything is computed if its voxels or its export would take more than half of the free memory, or of what a limit on the process or container leaves. It gives the count, the bytes and a `voxel_size` that would fit.
- The grid of a boolean is as large as its result can be, not as all operands together: the box of `a` for `a - b`, what both share for `a & b`. The voxels and the default mesh stay the same, but `part.grid` and the shape of the array can be smaller. `part.grid` is known before the part is rendered.
- `a | b` and the others always give a `CSGModel`, also for parts that are rendered already, and so does `~a`. It was a plain `VoxelModel` there.
- `VoxelGrid.voxel_size_vector` is the real voxel size, `extent / res_vector`. It is smaller than the requested size when the extent is not a whole number of voxels. The requested size is the new `VoxelGrid.voxel_size`. Limits and resolution are unchanged.
- `render_surface_mesh()` returns a copy of the mesh that the part keeps, no longer that mesh itself. What was done to it, such as `mesh.points *= 2`, went into the next 3MF file, and into the next STL file that is not written straight from the voxels.
- `render_cdt_grid()` gives true distances. It counted steps, the smallest side of a voxel for each: slanted distances were too short, those across flat voxels far too short (1.2 for 4 mm), and none was over 127 voxels. It works without the compiled kernel now.
- An STL export that can't write all of its file raises an `OSError`. On a full disk the default export left half a file without a word. `export`, `save_stl` and `save_3mf` now write beside the file and rename at the end: after an error no half file is left, and what was there before still is. Until then both take room on the disk.
- `w_expon` of the wavy gyroids has to be a whole number from 1 on. The rest was cut off, so that 2.9 gave the part for 2.
- `isovalue` moves the faces the right way where voxels are more than four times as long as wide: they moved by a fixed length, whatever was asked. With `only_largest_component` it warns of what was left out, as without.
- A standing cylinder has a grid that fits, as a centered one has: a quarter of the memory. Where its radius isn't a whole number of voxels, the voxels lie up to half a voxel elsewhere than before, no less exact. A rod by itself, up to one voxel thick, no longer slips between them.
- A scaled shape gets the same voxels as one made in that size. A box scaled to a half came out a voxel larger.
- `from_mesh()` refuses a voxel size larger than the whole mesh, as the shapes do: a file in metres came in as one voxel. `plaster_flow_check` and `pore_stats` refuse a voxel size that isn't the envelope's, also when the solid is an array. `lint` counts the pieces of an open mesh alike wherever it lies.
- A union or a chain of cuts can have any number of parts. From about 1000 on it ended with a `RecursionError`.
- `exact=True` works with `method='cdt'` where the kernel is not compiled. It ended with an error of Python's.
- `method='cdt'` works on grids of more than two billion samples. From about 1290 voxels a side at `mc_stride=1` it ended Python.
- The compiled functions refuse a transform matrix, coordinates or points that don't fit, when called directly. They read past the end of an array.
- `render_cdt_grid()` refuses an `mc_stride` that is no whole number from 1 on. 0 ended Python, and 1.5 gave a part of twice the size.
- A kernel that you compiled before counts as outdated: build once more. `python setup.py build_ext` fails when Cython or numpy is missing. It printed a warning and reported success.
- SciPy, PyVista and psutil are installed along with VoxelCAD. Without PyVista and psutil it could not be imported, and without SciPy not export.

### Added

Warnings and refusals:

- `export()` returns an `ExportReport`: the triangles written, the volume they enclose, the volume of the filled voxels, and the share kept. Printed, it is one line. It returned `None`.
- `ThinWallWarning` also when a fifth of the solid or more lies in walls or posts that are thin for the sampling. They have mesh near them, so nothing was said: a gyroid of 10 mm at the default stride kept 57 % of its volume in silence.
- `voxelcad.ThinWallWarning`, from `export()` and `render_surface_mesh()`, when the mesh misses part of the solid. Thin walls could vanish without a word: a gyroid of 332 mm^3 was written as 0.9 mm^3. It also finds single posts, fins and fields of posts that vanished from a big solid. The warning gives the numbers, the place where most voxels are missing, and what to do, and comes again when a cached mesh is used again. For an offset surface the part before the offset is checked. Low ribs and letters can still vanish unseen: the [export page](docs/user/exporting.md#what-the-checks-dont-see) lists the limits.
- `voxelcad.ClosedGapWarning`, from the same two, when the mesh closes gaps of the solid: slots and holes that fill up, and channels that are sealed into hollows although they are open in the voxels. Nine holes of 0.8 mm through a block of 0.25 mm voxels were sealed, all of them, without a word. Cavities made on purpose stay silent. The [export page](docs/user/exporting.md#thin-walls-and-narrow-gaps) lists the narrowest gaps that stay open, and what the check does not see.
- `only_largest_component=True` emits a `ThinWallWarning` when it leaves out more than 3 % of the solid that is connected to the largest piece in the voxels. Where the mesh had lost a thin bridge, half a part could go missing.
- An export of an empty part says why it is empty: a rod thinner than a voxel, with a `voxel_size` to try, or a cut that took everything away.
- A boolean of parts whose voxel sizes are more than a factor of 2 apart emits a warning with both, and tells which one is used. One part without a `voxel_size` takes the default of 0.01, and a cube of 20 mm became 2040 x 2040 x 3002 voxels.

Files:

- `export("part.3mf")` writes a 3MF file, with the options of STL. It carries its unit, millimetres, and its triangles share their points. `voxelcad.mesh_3mf.save_3mf()` does the same for a finished mesh, and warns when that is not closed.
- `VoxelModel.from_mesh()` turns a closed surface into a part to edit: an STL, PLY, OBJ or 3MF file, or a PyVista mesh. `VoxelModel` can be imported from `voxelcad`. `voxelcad.mesh_3mf.read_3mf()` reads a 3MF file as a mesh in millimetres, with its transforms and components applied.
- `export()` takes a `Path`, and `.STL` or `.3MF` in capitals. The error for other names lists the formats.

Finished meshes:

- `export(..., exact=True)` and `render_surface_mesh(exact=True)` move the mesh onto the shapes the part is made of: flat faces come out flat, edges sharp and rims round. It works for all primitives, transforms and booleans, and the mesh is as closed as without. Arrays and imported meshes in a part keep their mesh. Off by default.
- `voxelcad.mesh_repair`: `closure_report()` counts what keeps a mesh from being closed, and `watertight_to_budget()` gives a closed mesh of a part under a number of triangles or a file size.
- `voxelcad.mesh_repair.decimate()`, which `target_reduction` uses, cannot open a mesh: a closed one stays closed and keeps its pieces, cavities and holes. Nor do its triangles come to pass through each other: one in six did at a reduction of 0.9. VTK's decimation, used before, opened 91 of 200 gyroid parts, and is still used without the compiled kernel. A warning tells when `target_reduction` was too much for a part.
- `voxelcad.mesh_texture.displace_texture()` puts a fine faceted relief on a finished mesh: `cube_corner`, `pyramid` or `octahedron`, in one tier or several. It moves points and adds no triangle, so a closed mesh stays closed. In inner corners, gaps and thin walls the relief is made lower, so that the sides don't pass through each other, and a warning tells when that took more than 5 % of it.

`voxelcad.mfg`, checks whether a part can be made:

- `measure_wall_thickness()` gives the local thickness at every voxel, the largest ball that fits in the wall there. `open_thin_walls()` removes what is thinner than a given wall and reports how much, and whether the part fell apart. `plaster_flow_check()` tells how much of the void of a porous part a ball of the plaster's size cannot reach from outside, and how much of that is pockets it would fit into (`blocked_pct`) or places too narrow for it (`narrow_pct`). `pore_stats()` gives its pore sizes. They take a model or a boolean array.
- `lint()` checks a mesh or a model against a vendor's rules: size, closed or not, shells that cross or face the wrong way, thinnest wall and wire, clearance, number of parts and file size. Thickness is measured with rays through the mesh, not on voxels. What can't be decided says `LOOK`. `SHAPEWAYS_STERLING_SILVER` is a preset, `VendorRules` makes others, and `fit_to_byte_budget()` brings a mesh under a file size.

Other:

- `ENV.kernel_status()` tells whether the compiled kernel is there and in use, why not, what a build lacks, and the command that builds it for the way this copy was installed.
- Docs: pages of their own for [exporting](docs/user/exporting.md), [finishing a mesh](docs/user/finishing.md) and [importing](docs/user/importing.md); how long the cells of a gyroid are and how thick its walls; recipes for [text](docs/user/geometry-catalog.md#text-and-other-outlines) and for [wedges, slots, countersinks and extrusions](docs/user/wall-bracket.md); `Cube([x, y, z])`.
- `plot(mode="surf")` takes the options of `render_surface_mesh()`, such as `exact=True`. An unknown option, or another `mode`, is refused with a message that names `plot()`.

### Faster and smaller

- Cutting a part with a block of 500 mm took 2 GB for each operand, and now less than 1 MB.
- Rendering without the compiled kernel takes half the memory, 1.2 bytes for each voxel, not 2.2, as the check for free memory had assumed. A ball on 302^3 voxels takes 0.07 s, not 0.24.
- `OMP_NUM_THREADS` and `OMP_THREAD_LIMIT` limit the threads of the kernel and of the search for an offset surface. The kernel took one for each CPU, whatever they said, and the export some more.
- A single shape renders on all threads. It took one where a slice of its grid was not a multiple of eight voxels, which is most of the time: a gyroid on 502^3 voxels takes 0.03 s on 32 CPUs, not 0.2.
- A boolean keeps three volumes in memory while it is rendered, where it kept one for each part, and evaluates each part only where it is: a plate with 300 holes takes 0.5 s in place of 7 s. Patterns made by doubling (`p = p | p.translate(d)`) and then rendered take longer, 0.5 s for 1024 cylinders in place of 0.2 s.

### Fixed

Meshes:

- Meshes from the fused kernels (the default export) had open edges where a solid meets itself along the diagonal of a cell, as thin or ragged gyroid walls do: up to 18,864 on one test part. They are closed now, and walls that touch that way stay connected.
- A mesh could miss a few triangles where a small detail lies between the samples that the kernel looks at to find out whether a surface is near: 2 of 240 parts with regular rows of small holes, at the default `mc_stride`.
- A deep solid smoothed with a high `lowpass_order` got stray surfaces inside.
- `render_surface_mesh()` returned the mesh of the first call whatever the options of the next one, and `export()` did the same where it goes through that mesh (`only_largest_component=True`, or no fused kernels). A second call with another `mc_stride`, `lowpass_cutoff`, `lowpass_order`, `isovalue`, `method` or `only_largest_component` now makes a new mesh.
- An STL file written by way of a mesh holds its triangles as they are. PyVista turned whole patches over next to an edge with four triangles, and a part of 138 mm^3 was read back as 93.
- `render_volume_mesh()` and `render_uniform_grid()` lie where the part is, like the surface, and no longer at the origin. The first makes a new mesh when `voxel_data` or `grid` was replaced.
- `compute_normals=False` holds for every STL export, also with `target_reduction`, `isovalue`, `exact` and `only_largest_component`.
- A mesh put into `pv_surf` is written to STL as well. `export()` wrote it to 3MF only, and the voxels to STL.
- `method='cdt'` read its distance field two strided voxels off, and could emit stray surface at the grid border.
- Without the compiled kernel, `method='cdt'` at `mc_stride=1` left a part open where it reaches the end of its grid.
- `render_cdt_grid()` placed its samples 1.5 voxels (at stride 1) too far along each axis.

Installation:

- `pip install` compiles the kernel. It was left out, and the default smoothing export failed until `build_ext --inplace` was run by hand. Without a working compiler the install still succeeds, without the kernel; without OpenMP the kernel is single-threaded. The source distribution contains the `.pyx` file.
- A missing or broken kernel is reported with the reason and the build command. The import error was dropped, and the command named did not work for a copy installed by pip.
- A kernel compiled from another version of the source is no longer used. After a `git pull`, or a reinstall that could not compile, the old one stayed in place, `kernel_status()` called it fine, and an export could end in a TypeError. The build now puts a hash of the source into each kernel, and the import compares it. The import warning, `kernel_status()` and the export error name the kernel and the command that rebuilds it.
- `make`, `make install` and `make build` use the branch that is checked out. They switched to another one and pulled it. `make benchmark` runs the benchmarks, without the package `super_utils`, which is not public; it found none.
- In an environment without pip (`uv venv`) the advised build command uses uv.

Other:

- `union_all()` printed a line for each part.
- The examples run again. Five called `render_surface_mesh_edt()`, which no longer exists, and a notebook needed `trame`.
- Docs: the finer voxel size of two is used, not the coarser; scaled parts keep their voxel size; for a fit use `mc_stride=1`, since `method='cdt'` is no more precise; `compute_normals` is True by default; the values of `render_cdt_grid()` are steps along axes and diagonals, not true distances. The mold example used `block & ~part`, which keeps only the box around the part; the README examples raised a TypeError and a thin-wall warning; snippets lacked imports or used an undefined `model`.

## [0.1.0] - 2026-04-02

First public release of VoxelCAD — a Python 3D CAD library for voxel-based
solid modeling with numpy and Cython streaming kernels.

### Added

- **Geometry primitives**: Cube, Sphere, Cylinder, GyroidCube (with lattice parameters), WigglyGyroidCube, HyperWigglyGyroidCube
- **Boolean operations**: union (`|`), intersection (`&`), difference (`-`), XOR (`^`), complement (`~`) with three-tier dispatch:
  - Tier 1: byte-level bitwise ops for same-grid operands (~0.3 ms)
  - Tier 2: render-on-grid for compatible grids
  - Tier 3: CSG (Constructive Solid Geometry) tree with query-planned execution for arbitrary combinations
- **Affine transforms**: translate, rotate (x/y/z), scale with 4x4 matrix composition and lazy evaluation
- **Packed bit storage**: 8x memory reduction via `np.packbits` with F-order layout for cache-friendly Z-slice access
- **Cython streaming kernels**: fused evaluate-and-pack with OpenMP parallelism (60x speedup over NumPy vectorized at 1024^3)
- **STL export pipeline**: SDF (Signed Distance Field) + FFT (Fast Fourier Transform) Butterworth low-pass + Lewiner MC (Marching Cubes), eliminating meshfix entirely
  - Fused streaming kernel: packed bits to binary STL in a single pass (~10 ms at 128^3)
  - Fused mesh export: packed bits to PyVista PolyData with pthread convolution/MC overlap
  - CDT (Chamfer Distance Transform) precision path for distance field visualization
  - Configurable smoothing: `lowpass_cutoff`, `lowpass_order`, `mc_stride`
  - `only_largest_component` option for clean single-body output (LCC — Largest Connected Component extraction)
- **Surface mesh extraction**: `render_surface_mesh()` with CDT and fast_smooth methods
- **CDT volume exposure**: `render_cdt_grid()` for distance field visualization and analysis
- **Environment configuration**: `voxelcad.environment` module for `voxel_size`, `use_cython`, `log_level` settings
- **Benchmark suite**: 14 benchmarks covering render, boolean ops, transforms, and STL export with super_utils BenchmarkBase integration
- **Test suite**: 100 tests covering primitives, transforms, CSG, export winding, endian regression, edge cases, and fallback paths
- **Documentation**: architecture docs, getting-started guide, geometry catalog, boolean operations guide, transforms guide, performance guide, troubleshooting, and CONTRIBUTING.md
- **Examples**: 8 runnable examples from hello_world to gyroid electrode support plugs

### Performance (Linux aarch64, Cython enabled, 128^3 grid)

| Operation | Time | Memory |
|-----------|------|--------|
| Sphere render | 23 ms | <1 MB |
| Same-grid boolean | 0.3 ms | 2 MB |
| CSG 4-primitive tree | 89 ms | 11 MB |
| Sphere STL export | 12 ms | <1 MB |
| Gyroid+Sphere STL export | 18 ms | <1 MB |
