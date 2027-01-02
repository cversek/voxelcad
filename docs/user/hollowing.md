# Hollowing a Part

`hollow()` takes the inside out of a part and leaves a shell of even thickness, with holes where liquid or powder can run out. That saves resin, powder or metal. The outside keeps its shape, apart from the holes.

![An arch, and the same cut open: an even shell with a drain in each foot and a vent at the top](../pr_images/hollow.png)

```python
from voxelcad import Cube, Cylinder, hollow

arch = (Cube([40, 24, 30], voxel_size=0.25)
        - Cube([16, 30, 20], voxel_size=0.25).translate([12, -2, -1])
        - Cylinder(h=40, r=3, voxel_size=0.25).translate([20, 12, 10]))

shell, stats = hollow(arch, wall=2, drain_dia=3)

print(f"saved: {stats['saved_fraction']:.0%} of the material, "
      f"cavities: {stats['cavities']}")
for hole in stats['holes']:
    x, y, z = hole['at']
    print(f"{hole['kind']:5} at ({x:.1f}, {y:.1f}, {z:.1f}), "
          f"{hole['length']:.1f} mm long")
print(f"liquid that stays: {stats['left_fraction']:.1%}")
shell.export("shell.stl", mc_stride=1)
```

It prints:

```text
saved: 49% of the material, cavities: 1
drain at (6.1, 11.9, 0.0), 2.0 mm long
drain at (33.9, 11.9, 0.0), 2.0 mm long
vent  at (8.6, 8.6, 30.0), 2.0 mm long
liquid that stays: 0.0%
```

## The Wall

- **Never thinner than `wall`.** That holds in the voxels, at any angle and for voxels of any shape. Walls along the axes are `wall` thick, rounded up to whole voxels. Slanted walls come out up to about one voxel thicker, so finer voxels save a little more.
- **The mesh can differ a little.** Use voxels of a third of `wall` or less, and export with `mc_stride=1`. Of 1 mm asked for, 0.94 mm and more was left in the mesh of test parts with voxels of 0.25 mm. A wall of a single voxel came out far too thin.
- **Holes have rims.** Where one goes through a slanted wall, its rim is a sharp edge, thinner than the wall. A strict check such as [`lint`](manufacturing-checks.md#a-vendors-rules) can report it.
- **Inner corners are round.** Material stays wherever a ball of `min_cavity` does not fit, so there are no cracks that hold resin. By default that is the larger of `wall` and `drain_dia`. A smaller number takes out more, down to what the holes need. A larger one leaves out the small cavities, each of which needs holes of its own, and often saves nearly as much.
- **A part that is too thin comes back as it was,** with `stats['cavities'] == 0`.
- **Thin parts of the design stay as thin as they are.** `hollow()` adds no material. [Measure the walls](manufacturing-checks.md#wall-thickness) if you aren't sure of them.

## The Holes

- **Which way is down?** `down='-z'` by default. Name the side that faces down while the part drains, for example `down='+x'`. For a part that is printed at an angle, turn it first: `hollow(part.rotate_x(30), ...)`. The result stays turned.
- **A drain wherever liquid would stand.** A cavity with several feet, like the one above, gets a hole in each. They go straight down, to the first open space. A bowl counts as open: what drains into it is out of the walls. `left_fraction` is what stays all the same, in puddles too small for a hole.
- **One vent near the top of each cavity** lets air in. A cavity with several high points still gets one, so some air can stay there if you fill it.
- **They go round what sticks out.** A hole moves aside rather than take off a spike, a stem or the tip of a cone. Where there is no better place, a warning says so, and another says if a hole cuts the part into pieces.
- **Look at where they come out** and how long they are. A `length` well above `wall` is a hole through something thick, such as a steep side. Another `down` often helps.
- **Your own holes.** `drain_dia=None` drills none. Cut them as you like:

```python
from voxelcad import Cylinder, Sphere, hollow

shell, _ = hollow(Sphere(12, voxel_size=0.25), wall=2, drain_dia=None)
shell = shell - Cylinder(h=15, r=2, voxel_size=0.25).rotate_y(90)
shell.export("open_at_the_side.stl", mc_stride=1)
```

Without any hole the cavities stay closed. That is fine for a printer that lays down filament. Resin and powder would be locked in.

How wide? Print services give a least diameter for each material, often with at least two holes. Take theirs: a hole is never narrower than `drain_dia` in the voxels, and up to two voxels wider. The mesh can lose a few hundredths of a mm. A hole needs at least three voxels across.

## Limits

- The result is voxels, so `export(exact=True)` can't be used on it. To keep flat faces exact, cut the cavity as a shape of its own: `Cube(20) - Cube(16).translate([2, 2, 2])`.
- A closed hollow that the part had before becomes part of the cavity if the two meet. One that lies near the outside stays as it is, closed, with a wall between it and the cavity. A hole that has to pass it opens it.
- A hole goes straight, and only up or down. It doesn't look for a place where it can't be seen.
- Arrays work too: `hollow(V, 2, 3, voxel_size=0.25)` returns an array, and `at` counts from the corner of its first voxel.

A block with a bore took 2 to 4 s on 200^3 voxels and about a minute on 400^3, with 8 threads on a busy machine. Memory peaked 0.3 and 2.5 GB above the part. Without the compiled kernel the result is the same, and 200^3 took 17 to 39 s.
