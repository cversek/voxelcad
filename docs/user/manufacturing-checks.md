# Manufacturing Checks

Can the part be made? `voxelcad.mfg` measures wall thickness, removes walls that are too thin, tells how much of a porous part the casting plaster can reach, and reports pore sizes. `lint` checks a finished mesh against the rules of a print or cast service.

These checks are about the process: a caster or printer that needs walls of 0.6 mm. A `ThinWallWarning` during export is another matter: there the *mesh* lost a wall because it samples too few voxels, see [Warnings](exporting.md#warnings).

| Question | Function | Looks at |
|----------|----------|----------|
| How thick are the walls? | [`measure_wall_thickness`](#wall-thickness) | Voxels |
| What is left without the thin ones? | [`open_thin_walls`](#removing-thin-walls) | Voxels |
| Does the plaster get everywhere? | [`plaster_flow_check`, `pore_stats`](#plaster-flow) | Voxels |
| Will the service take the file? | [`lint`](#a-vendors-rules) | The mesh |

## Example

```python
from voxelcad import Cylinder, GyroidCube, VoxelModel
from voxelcad.mfg import (measure_wall_thickness, open_thin_walls,
                          plaster_flow_check, pore_stats)

envelope = Cylinder(h=8, r=5, center=True, voxel_size=0.1)
part = envelope & GyroidCube([10, 10, 8], lattice_param=[0.25, 0.25, 0.4],
                             thresh1=-0.45, thresh2=0.45,
                             center=True, voxel_size=0.1)

# Thickness at every voxel, in mm; 0 in the void
t = measure_wall_thickness(part)
print(f"thickest wall {t.max():.1f} mm")

# Remove what is thinner than 0.6 mm
opened, stats = open_thin_walls(part, None, min_wall=0.6)
print(f"too thin: {stats['sub_spec_before']:.1%} of the solid, "
      f"afterwards {stats['sub_spec_after']:.1%}")
print(f"largest piece: {stats['largest_component_fraction']:.1%}")

# The result is an array; put it back into a model to go on
castable = VoxelModel(grid=part.grid, voxel_data=opened)
castable.export("castable.stl", mc_stride=1)

# Can plaster with grains and films of 0.5 mm fill it?
flow = plaster_flow_check(castable, envelope, None, plaster_dia=0.5)
print(f"trapped: {flow['trapped_pct']:.1f}% of the void, in pockets: {flow['blocked_pct']:.1f}%")
pores = pore_stats(castable, envelope)
print(f"pores: median {pores['median']:.1f} mm, largest {pores['max']:.1f} mm")
```

It prints:

```text
thickest wall 0.8 mm
too thin: 19.6% of the solid, afterwards 0.0%
largest piece: 100.0%
trapped: 0.3% of the void, in pockets: 0.0%
pores: median 2.2 mm, largest 2.3 mm
```

All functions take a model, or a 3D boolean array and its voxel size: `measure_wall_thickness(V, 0.1)`. The voxel size can be three numbers. With a model, pass `None` to use the model's own.

![Wall thickness before and after removing walls under 0.6 mm](../pr_images/mfg_thickness.png)

## Wall Thickness

The thickness at a voxel is the diameter of the largest ball that fits inside the solid and contains that voxel. A wall has the same thickness at its skin as in its middle.

- **Resolution.** Thicknesses are whole numbers of voxels. A wall of `n` voxels along an axis measures exactly `n`. Walls at an angle came out within about one voxel, and from 3 voxels up never below their thickness rounded down to whole voxels. Thin rods and small spheres can read up to 1.6 voxels low. Use a voxel size of `min_wall / 6` or less, and one that divides `min_wall`: a `min_wall` of 0.6 on voxels of 0.25 asks for 3 voxels, 0.75.
- **Ask for a little more than the hard limit.** Near the limit the check passes some walls that are too thin. With `min_wall` at 6 voxels, no plate of 5 passed, but 67 % of those of 5.5 did. Where a thinner wall would be rejected, give `min_wall` half a voxel to one voxel more. Rods and balls err the other way: a rod of exactly `min_wall` mostly goes, and one half a voxel thicker stays.
- **Sharp edges are thin.** No large ball reaches into the corner of a box: the last voxel there measures 3 voxels at most, however large the box. `(t < 0.6).any()` is therefore true for nearly every part. Look at how much is too thin, and where, or at what `open_thin_walls` leaves.
- **The grid border is a surface.** Outside the grid there is nothing. For a cut-out of a larger part, pad the array first with `np.pad(V, n, mode="edge")`.
- **Bulky parts take long.** Pass `max_thickness`, a little above the wall you care about; everything thicker is then reported as that size.

`distance="chessboard"` uses the distance along the axes instead. It calls oblique walls much too thin, so walls that are fine get removed. It is there for comparison, and for box-shaped parts whose edges should stay sharp: `open_thin_walls` then keeps every box of `min_wall`, corners included, although `measure_wall_thickness` reads those corners as thinner.

## Removing Thin Walls

`open_thin_walls(part, voxel_size, min_wall)` keeps exactly the voxels that measure `min_wall` or more (with `distance="chessboard"` also the edges of boxes, see above). It never adds material, and a second pass changes nothing. It returns the new array and:

| Key | Meaning |
|-----|---------|
| `sub_spec_before`, `sub_spec_after` | Share of the solid thinner than `min_wall`; measured again on the result, where it is 0 |
| `retained_fraction` | Share of the solid that is left |
| `largest_component_before`, `largest_component_fraction` | Share of the largest connected piece, before and after |

Check the last two rows together. In the example, `lattice_param=[0.25, 0.25, 0.5]` with thresholds of 0.5 loses the walls that hold it together, and the largest piece drops from 100 % to 22 %. Such a part needs thicker walls, not an opening. A lattice on a solid base can go altogether, and the base that is left is still one piece: the largest piece then says 100 %, and only `retained_fraction` tells.

## Plaster Flow

`plaster_flow_check(solid, envelope, voxel_size, plaster_dia)` moves a ball of `plaster_dia` in from outside and reports how much of the void inside `envelope` it cannot cover. A sealed cavity is trapped, and so is everything behind a throat narrower than the ball. A larger ball never traps less.

Two kinds of void are trapped, and only one of them spoils a casting:

- **`blocked_pct`**: the ball has room there, but no way in, or the cavity is sealed all around, however fine. The plaster leaves such a pocket empty, and the metal fills it.
- **`narrow_pct`**: open, but the ball never fits, as in sharp corners and fine slots. Every lattice has some. A lot of it means that the pores are finer than the plaster.

They add up to `trapped_pct`. So look for a `blocked_pct` of 0 first. `return_map=True` adds `trapped` and `blocked`, arrays that show where.

![Void that plaster reaches and void that it does not](../pr_images/mfg_plaster.png)

A voxel counts as filled at its middle, and the ball may overlap the corner of a filled voxel whose middle it doesn't reach. That is right for a smooth part, and round channels measured up to two voxels narrower than they are, never wider. Detail of about one voxel isn't judged reliably: there the check can call void reachable that isn't. Give the ball several voxels.

This is geometry: whether the plaster fits, not how long it takes or whether air stays behind.

`pore_stats(solid, envelope)` gives the pore sizes: `median` is the typical channel, `max` the largest pore, and 5 % of the void is in pores of `p5` or smaller. Balls stay inside the envelope, so pores cut by the outer surface count as smaller there. That makes `p5` the least reliable of the three.

## A Vendor's Rules

`lint(mesh, rules)` checks what gets a file rejected, before the upload:

```python
from voxelcad import Cylinder, GyroidCube, VoxelModel
from voxelcad.mfg import (SHAPEWAYS_STERLING_SILVER, fit_to_byte_budget, lint,
                          open_thin_walls)

def lattice(t):
    return Cylinder(h=8, r=5, center=True, voxel_size=0.1) & GyroidCube(
        [10, 10, 8], lattice_param=[0.25, 0.25, 0.4], thresh1=-t, thresh2=t,
        center=True, voxel_size=0.1)

print(lint(lattice(0.45).render_surface_mesh(), SHAPEWAYS_STERLING_SILVER))

thick = lattice(1.0)
opened, _ = open_thin_walls(thick, None, min_wall=1.0)
mesh = VoxelModel(grid=thick.grid, voxel_data=opened).render_surface_mesh(
    only_largest_component=True)
mesh = fit_to_byte_budget(mesh, max_mb=5)           # last, on the finished mesh
print(lint(mesh, SHAPEWAYS_STERLING_SILVER))
```

The first is the part of the example above:

```text
Shapeways, 925 sterling silver, natural finish
size             10.0 x 10.0 x 8.0 mm       <= 89 x 89 x 100 mm        OK
least size       10.0 x 10.0 x 8.0 mm       >= 2.4 x 2.4 x 0.6 mm      OK
closed           0 faulty edges             none                       OK
shells           sound                      facing out, apart          OK
min wall         0.19 mm +- 0.003           >= 0.60 mm                 FAIL
wire             0.20 mm +- 0.006           >= 0.80 mm, free 1.00      FAIL
clearance        none this thin             >= 0.30 mm                 OK
parts            1                          <= 2                       OK
file size        9.5 MB                     <= 50 MB                   OK
RESULT: FAIL (min wall, wire)
```

Taking out its thin walls doesn't save it. The mesh of `castable` still has walls of 0.48 mm, since the opening is only as exact as its voxels, and pinholes of 0.03 mm. The second has thicker walls to begin with:

```text
min wall         1.07 mm +- 0.004           >= 0.60 mm                 OK
wire             0.96 mm, both ends held?   >= 0.80 mm, free 1.00      LOOK
file size        5.0 MB                     <= 50 MB                   OK
RESULT: LOOK CLOSER (wire)
```

That leaves one question for you. A wire held at both ends may be 0.8 mm, one that sticks out needs 1.0 mm. The thinnest ones here are struts at the outer surface that run into thicker material at both ends, so the part is fine.

- **Give it the mesh you will upload.** A model works too; it is checked with the mesh of `render_surface_mesh()`, which is [not the one](exporting.md#options) `export()` writes by default. Lengths are in mm.
- **How it measures.** From each triangle a ray goes through the material to the other side, and one through the gap in front. If the two sides face each other within 30 degrees, the ray's length is the thickness, or the gap. It is as exact as the mesh, whatever the voxels were. A mesh from voxels is thinner than its design in places: in tests on voxels of 0.07 and 0.1 mm it read up to 2 voxels low and up to 1.5 high.
- **Limits.** A neck or a gap thinner than 0.001 mm, as between two bodies that only touch along an edge, can be passed over: the folds that decimation leaves are that thin too. Rough surfaces take long: 26000 triangles took 1 s smooth and 50 s with bumps of 0.6 of a triangle.
- **Sharp edges don't count as thin walls.** A wedge of more than 30 degrees is an edge; a slimmer one fails, as a blade or a needle does.
- **A wire** is narrower than 2.5 times its thickness, a wall is wider. The `wire` line fails under the limit for a supported wire. Up to the limit for a free one it says `LOOK`.
- **Raised or engraved detail counts.** A ridge 0.4 mm wide is a thin wall and a line engraved 0.2 mm wide a narrow gap, however low they are, if the mesh shows them with sides. The default mesh rounds what is up to 3 voxels high or deep into a gentle bump, and the check passes it: on voxels of 0.1 mm, ridges 0.3 to 0.5 mm wide and lines 0.1 and 0.2 mm wide were found from 0.4 mm on. Check such parts with `render_surface_mesh(exact=True)`, which showed all of them. Vendors often allow more there. Only burrs and folds narrower than a twentieth of the smallest limit, 0.015 mm here, are passed over.
- **Round walls read a little thin,** since a mesh is flat between its points: a bore of 5 mm from voxels of 1 mm reads 4.66. That errs on the safe side. Flat walls read right with `exact=True`: one of 4 mm reads 3.8 to 3.9 on the default mesh, and 4.00 on the exact one.
- **`LOOK` means that it can't tell.** A thickness is closer to the limit than the facets allow, which the `+-` shows, or the mesh isn't closed, or its shells are wrong: turned inside out, or crossing each other. Join bodies that overlap (`a | b`) before the export.
- **Read the results** with `report.passed` and `report["min wall"].measured`.

On one core of a busy machine a solid ball of 60 mm with 850000 triangles took 25 s, a thin-walled gyroid of 60 mm with 800000 took 85 to 95 s, and a hollow box of 60 mm 10 to 16 s. Memory peaked at 1.2 GB for the ball.

`SHAPEWAYS_STERLING_SILVER` holds what the vendor's page said on 2026-12-23; its `source` names the page. Rules change, so check it before you order, and make your own with `VendorRules(...)` or `dataclasses.replace(...)`.

## Time and Memory

Measured with 8 threads on a busy machine, so read the times as rough. Memory is the peak above the input array. The gyroid has `lattice_param=0.25`, thresholds of 0.45 and voxels of 0.1.

| | Gyroid, 200^3 | Gyroid, 400^3 | Block, 200^3 |
|---|---|---|---|
| `measure_wall_thickness` | 4 s | 105 s | 3 s with `max_thickness` at 7 voxels |
| `open_thin_walls`, 6 voxels | 2 s | 17 s | 2 s |
| `plaster_flow_check`, 6 voxels | 2 s | 11 s | |
| `pore_stats` | 24 s | 3.5 min | |
| peak memory | 0.3 GB | 2.1 GB | 0.5 GB |

`measure_wall_thickness` and `pore_stats` look at every size from the thickest down, so their time grows with the thickness in voxels too; `max_thickness` ends that.

Without VoxelCAD's compiled kernel the results are the same and the times 2 to 3 times as long, on a solid block 10 to 25 times.
