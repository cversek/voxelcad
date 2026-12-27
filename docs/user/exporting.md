# Exporting

`export()` draws a smooth surface around the voxels and writes it to a file. The ending of the name picks the format.

```python
from voxelcad import Sphere, Cube

part = Cube(size=8, voxel_size=0.1, center=True) - Sphere(r=4.5, voxel_size=0.1)
part.export("part.stl")
part.export("part.3mf")
```

| You want | Do this |
|----------|---------|
| A part for the printer | `export("part.3mf")`; the defaults are fine for walls of 3 voxels and rods of 4 |
| A fit, thin walls, letters, narrow slots | `mc_stride=1`, see [Thin Walls and Narrow Gaps](#thin-walls-and-narrow-gaps) |
| Clearance around a part, or a shell | `isovalue`, see [Offset Surfaces](#offset-surfaces) |
| A smaller file | See [Finishing a Mesh](finishing.md#fewer-triangles) |
| To know what a warning means | See [Warnings](#warnings) |
| To know whether a wall can be printed or cast | See [Manufacturing Checks](manufacturing-checks.md) |

<a id="3mf"></a>
## File Formats

| | `.stl` | `.3mf` |
|---|---|---|
| Unit | None; slicers take it as millimetres | Millimetres, stated in the file |
| Triangles share their points | No, the slicer sews them together | Yes |
| Size | 50 bytes for each triangle | Less than a third of that |
| Time to write | 0.2 to 0.5 s per million triangles | About 2 s per million triangles |
| Memory | Written while it is made | The whole mesh, see [Time and Memory](#time-and-memory) |

Both hold the same triangles and take the same options. In a 3MF file all pieces of a part are one object, so they keep their places. Names in capitals (`PART.STL`) and `Path` objects work too.

<a id="export-parameters"></a>
## Options

| Option | Default | Meaning |
|--------|---------|---------|
| `mc_stride` | 2 | Keep every second sample of the smoothed voxels in each direction. 1 keeps all: four times the triangles and four to ten times the time |
| `isovalue` | 0.0 | Move the surface inward by this many mm; negative moves it outward |
| `exact` | False | Move the mesh onto the shapes themselves: flat faces, sharp edges, round rims. See [Exact Faces](#exact-faces) |
| `target_reduction` | 0.0 | Share of the triangles to remove: 0.9 leaves a tenth |
| `only_largest_component` | False | Keep only the piece that encloses the most, with its cavities. They count in: a hollow ball can win over a solid cube with more material |
| `lowpass_cutoff` | 0.25 | What to smooth away: detail finer than this many cycles per voxel. Lower is smoother, up to 0.5; 0 turns the filter off |
| `lowpass_order` | 4 | How sharp the filter is, from 1 on. Higher leaves ripples next to thin features |
| `filter_first` | True | Smooth all voxels, then sample. See [Other Ways to Smooth](#other-ways-to-smooth) |
| `method` | `'auto'` | `'cdt'` smooths a distance field. See [Other Ways to Smooth](#other-ways-to-smooth) |
| `cache` | True | Keep the mesh for the next call, where the options need the whole mesh |
| `compute_normals` | True | Write the direction of each triangle into the file. STL only |

An option that does not exist is refused, and so is a value that makes no sense.

`render_surface_mesh()` returns the same surface as a PyVista mesh and takes the same options, except `compute_normals`. **Its default is `mc_stride=1`**, that of `export()` is 2, and `plot(mode="surf")` takes 2. Pass `mc_stride` to both when you compare them. `plot(mode="surf")` takes all these options as well: `plot(mode="surf", exact=True)`.

## Thin Walls and Narrow Gaps

A wall can fall between two samples and a gap can close. The thinnest that came out in one piece, or open from end to end, in every position and tilt tried (100 for walls, 60 for slots, 30 for holes), in voxels:

| `mc_stride` | Plate | Square rod | Round rod | Slot | Round hole |
|-------------|-------|------------|-----------|------|------------|
| 1 | 2 | 2 | 3 | 2 | 2.5 |
| 2 (default) | 2 | 3 | 4 | 3 | 4 |
| 3 | 3 | 5 | 5 | 5 | 5 |
| 4 | 4 | 6 | 6 | 6 | 7 |

In one piece is not yet the right thickness. Plan for more:

| | Voxels to plan for | At the default |
|---|---|---|
| Wall | `mc_stride + 1` | 3 |
| Slot | `1.5 * mc_stride`, rounded up, at least 2 | 3 |
| Rod or round hole | `2 * mc_stride`, at least 3 | 4 |

At the default, a wall of 3 voxels keeps 91 % to 112 % of its volume, and a gap of 3 voxels 99 % to 121 %. Rods come out thinner: upright ones of 3 voxels keep 18 % to 94 %, of 4 voxels 56 % to 94 %.

If your part needs more, use `mc_stride=1`, or a smaller [`voxel_size`](performance-guide.md#resolution-selection) if a wall is about one voxel thick.

**Coarser strides.** At `mc_stride=3` and 4 the surface is in the right place but a little rough: its facets are off by 10 degrees at 4. A `lowpass_cutoff` of about `0.7 / mc_stride` smooths it (5 degrees), but takes more from thin walls and corners: a cube of 30 voxels then keeps 95 % of its volume, not 97 %.

## Exact Faces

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
| Bracket with two holes | 0.61 | 0.02 | 1.6 | 0.36 |
| Gyroid, walls of 4 voxels | 0.75 | 0.10 | 2.7 | 1.09 |

- **Works with** all primitives, the gyroids, every transform and boolean, `target_reduction`, `only_largest_component`, 3MF, every `mc_stride` and `method`. `target_reduction` gets much further, for a flat face needs few triangles: the box is still right with 14 of its 5500.
- **Only shapes have an exact surface.** What came from an array or `from_mesh()` keeps its mesh, the rest of the part is still exact. If nothing in the part is a shape, it raises a `ValueError`. So does `isovalue`, which moves the surface off the shapes.
- **It brings nothing back.** A wall, slot or hole that the voxels lost stays lost, and is warned about as before.
- **Closed as before.** Slots, square and round holes, posts and ribs come out clean at the default stride. A plate with one of five such features was right to 0.25 voxels in each of 120 random places and tilts. Where the shapes are as fine as the samples, such as a wall of one voxel between two holes, or a lattice wall that grazes a rim, the mesh keeps the place it had, and an edge can show a nick. There `mc_stride=1` or a smaller `voxel_size` helps.
- **Round faces are made of flat triangles**, about `mc_stride` voxels long.
- **Very sharp edges end early.** From 15 degrees on an edge is where it belongs. A wedge of 10 degrees ends 5.6 voxels early at `mc_stride=1` and 10 at 2, as without `exact`, for the voxels lost its edge. A cone's tip stays blunt by about a third of a voxel.
- **It takes time:** 16 to 29 s and 1.3 to 1.7 GB for a million triangles, on one core of a busy machine. Fine detail takes longer: a lattice dish of 390,000 triangles, with walls that meet its rim all around, took a minute, and so can a small part whose detail is as fine as its samples. The wavy gyroids are of that kind: with their default ripples and 40 voxels a side, `WigglyGyroidCube` took over a minute and `HyperWigglyGyroidCube` over three, and the mean error only went from 0.25 to 0.15 voxels.

**Without `exact=True`,** use `mc_stride=1` for a fit. The distance between two faces of a cube, with voxels of 0.2 mm:

| Cube | `mc_stride=1` | Default | `mc_stride=2` with `method='cdt'` or `filter_first=False` |
|------|---------------|---------|-----------------------------------------------------------|
| 10.0 mm | 9.999 | 10.017 | 9.998 |
| 10.1 mm | 10.103 | 10.050 | 9.904 |
| 10.2 mm | 10.199 | 10.146 | 9.998 |

The faces of a single shape lie between two voxels. Wherever they fall on the samples, they come out within 0.2 voxel at `mc_stride=1`, and within 0.4, 0.9 and 1.3 voxels at 2, 3 and 4. In a boolean all parts share one set of voxels, and a face can be up to half a voxel off, also at `mc_stride=1`. Edges and corners come out slightly round.

## Offset Surfaces

`isovalue` moves the whole surface by a distance in mm: a clearance for a fit, or the inside of a shell.

```python
from voxelcad import Cube

part = Cube(size=8, voxel_size=0.2, center=True)
part.export("smaller.stl", isovalue=0.2)                  # each face 0.2 mm further in
part.export("larger.stl", isovalue=-0.2, mc_stride=1)     # each face 0.2 mm further out
```

- **Inward**, a wall thinner than twice the distance goes. Small pieces of it can be left; `only_largest_component=True` drops them.
- **Outward**, sharp edges come out round. Use `mc_stride=1` before a large step: the offset starts from the mesh, and a corner or thin edge that a coarse mesh lost does not grow back.
- **Cost.** A lattice of 300 voxels a side takes about 30 s and 3.4 GB at `mc_stride=1`, 4 s and 0.9 GB at 2.
- **Precision.** With voxels that are cubes each face moves by the distance. Along an axis where they are longer it can be off by a fifth of a sample at `mc_stride=1`, and by almost half of one at 2 or 3.
- The [warnings](#warnings) look at the part before the offset, not at the moved surface.

## What Was Written

`export()` returns a short report. In a notebook it shows below the cell when the export is the last line; in a script, print it:

```python
from voxelcad import GyroidCube

lattice = GyroidCube(10, lattice_param=0.2, thresh1=-0.15, thresh2=0.15, voxel_size=0.25)
report = lattice.export("lattice.stl")    # warns: thin walls
print(report)          # ... 56.7% of the filled voxels (97.5)
print(report.share)    # the same as a number, 0.567
```

This lattice lost over 40 % of its volume: its walls are still there, but much too thin, and a [warning](#warnings) says so. With `mc_stride=1` it keeps nearly all of it.

What is normal depends on the size of the part, because smoothing rounds its edges. Of 160 solid boxes, rods, tubes and balls, 8 to 32 voxels thick and turned at random, the default stride kept 88 to 99 %, the median 98 %. The low values are the smallest parts. At `mc_stride=3` it was 75 to 100 %, at `mc_stride=1` 96 % or more. So if a part of thin walls keeps clearly less than 95 %, export it once with `mc_stride=1` and compare the two.

The report has `triangles`, `mesh_volume`, `voxel_volume` and `share`. It describes the file, so an offset by `isovalue` changes the share too. `voxel_volume` and `share` are `None` for a mesh that you put into `pv_surf` yourself.

## Warnings

`export()` and `render_surface_mesh()` compare the mesh with the voxels. Each warning gives the numbers, a place to look at, and what to do.

| Warning | What happened | What to do |
|---------|---------------|------------|
| `ThinWallWarning` | The mesh holds less than half or more than one and a half times the volume of the voxels, or part of the solid has no mesh near it: a wall, post or fin is gone | `mc_stride=1`. If it still warns, the wall is about one voxel thick or less: use the `voxel_size` that the message names |
| `ThinWallWarning`: "Walls or posts are thin for this sampling" | A fifth of the solid or more lies in walls under about 0.8 samples, or posts under 1.4 (a sample is `mc_stride` voxels). They are there, but can come out weaker or with holes | `mc_stride=1` |
| `ThinWallWarning` about `only_largest_component` | More than 3 % of the solid was left out although it is connected to the piece that was kept: the mesh lost a thin bridge | The same |
| `ClosedGapWarning` | Slots or holes filled up, or channels were sealed into hollows. Powder and resin can't get out of those | `mc_stride=1`, then the `voxel_size` that the message names. If you passed `filter_first=False`, `method='cdt'` or `lowpass_cutoff=0`, leaving it out may be enough, and makes a smaller file. Necks thinner than a voxel, as between touching balls, need two or three voxels across |
| "The part is empty" | The file holds no triangles | See [Troubleshooting](troubleshooting.md#the-part-is-empty) |

The tip of a needle, or an edge under about 12 degrees, can give a `ThinWallWarning` too: it really is missing. A cavity made on purpose gives no `ClosedGapWarning`.

To silence one of them:

```python
import warnings
import voxelcad

warnings.simplefilter("ignore", voxelcad.ThinWallWarning)    # or voxelcad.ClosedGapWarning
```

The checks take time too. For a ball and a gyroid of 512 and 1000 voxels a side, with 8 threads on a busy machine, they added about half to the export at the default stride (2.3 s became 3.3 s for the large gyroid), and doubled it at `mc_stride=3` (0.6 s became 1.1 s).

### What the Checks Don't See

No warning does not mean that every detail is there. These go in silence.

On a big solid, where the mesh of the solid counts as near:

- **Low ribs, letters and logos.** At the default stride, strokes one or two voxels wide and up to four high can vanish completely, and strokes up to three wide and six high in part. Export fine raised or engraved detail at `mc_stride=1`, with strokes of at least 2 voxels.
- A lost post of one to three voxels that is less than `8 * mc_stride` voxels high (16 at the default), and a lost rib or fin less than `4 * mc_stride` high.
- A lost fin one voxel thick, if scraps of it stay. Of 40 such fins lost at the default stride 15 gave a warning.
- A plate, or a post of any height, one or two voxels thick close to a big solid (up to 6 voxels away at the default, up to 10 at `mc_stride=3`), and a rim one voxel thick around one.

Anywhere:

- **A slot or hole that is bridged** but stays open for the most part. A slot of two voxels that lies askew has bridges in nearly every tilt at the default stride, and none with `mc_stride=1`.
- **Thin walls that are less than a fifth of the part**, if they turn to lace or come out much too thin. Above that share there is a warning, but not for every lattice. Of those tried at `mc_stride` 2 to 4 whose mesh carried less than three quarters of what the voxels do, 11 of 200 made of walls gave none, and 49 of 118 made of posts. The [report](#what-was-written) shows many of those.
- Engraved lines and letters, and single round holes of one or two voxels, that fill up.
- **At `mc_stride=3` and above, most narrow slots and holes that fill up.** Those tried reach 0.7 to 1.0 times the limit of the check. At `mc_stride=4` a single hole of six voxels can fill up.
- A channel that is blocked but still open at one end.
- Sealed hollows of less than one sampled cell altogether, `(mc_stride * voxel_size)^3`, or 32 voxels at `mc_stride=1`.
- A lost loose piece of fewer than 64 voxels, as a lattice has at the corners of its box.
- With `only_largest_component=True`, bodies that are separate in the voxels as well.

The warnings are about walls that the *mesh* lost. Whether a wall is thick enough to be *made* is another question: see [Manufacturing Checks](manufacturing-checks.md).

<a id="export-performance"></a>
## Time and Memory

A gyroid of 512 voxels a side, with cells of 4 mm in a cube of 10 mm, on a busy machine with 32 CPUs. Memory is what the export takes besides the part:

| | Time | Memory | STL file |
|---|---|---|---|
| Default | 1.2 s | 39 MB | 161 MB |
| `mc_stride=1` | 6.5 s | 24 MB | 646 MB |
| `filter_first=False` | 1.9 s | 7 MB | 161 MB |
| `method='cdt'` | 3.2 s | 57 MB | 161 MB |
| `render_surface_mesh(mc_stride=2)` | 1.4 s | 580 MB | |
| `render_surface_mesh()` | 8.1 s | 2.1 GB | |

At 256 voxels a side the default takes 0.16 s and 8 MB.

A plain STL export writes the file while it makes the surface. A 3MF file, `target_reduction`, `only_largest_component` and `isovalue` need the whole mesh in memory, as `render_surface_mesh()` does. `target_reduction` is slow besides: about 5 s for 800,000 triangles.

<a id="export-methods"></a>
<a id="two-export-paths"></a>
## Other Ways to Smooth

The default smooths all voxels and keeps every `mc_stride`-th result. Two others are there for comparison and for special cases:

| | `filter_first=False` | `method='cdt'` |
|---|---|---|
| What it does | Keeps every `mc_stride`-th voxel and smooths only those | Smooths the distance to the surface, measured on every `mc_stride`-th voxel |
| When to use it | For the meshes of version 0.1.0, or the least memory | Where the [compiled kernel](troubleshooting.md#the-compiled-kernel-is-missing) is missing; the default needs it |
| Precision | Worse: see below | No better than `filter_first=False` |

Both let walls and gaps fall between the samples. The volume that flat walls and gaps of 3 voxels keep at `mc_stride=2`, worst and best case in percent:

| | Default | `filter_first=False` |
|---|---|---|
| Wall | 91 to 112 | 26 to 135 |
| Gap | 99 to 121 | 39 to 149 |

In both, `lowpass_cutoff` counts in cycles per sample, not per voxel. At `mc_stride=1` and with `lowpass_cutoff=0` the order makes no difference. `method='fast_smooth'` is another name for the default; an offset surface always goes the way it needs.

<a id="cdt-distance-field"></a>

## Distance Field

`render_cdt_grid()` gives the distance to the surface, in mm, as a PyVista volume: positive inside, negative outside. It is right to about half a sample. For a smooth surface at a distance use [`isovalue`](#offset-surfaces).

```python
from voxelcad import Sphere

part = Sphere(r=5, voxel_size=0.1)
grid = part.render_cdt_grid(mc_stride=2)
contours = grid.contour([0.0, 0.5, 1.0], scalars='cdt_distance')
```

`voxelcad._kernels.compute_cdt_field` gives the same as a NumPy array of float32.
