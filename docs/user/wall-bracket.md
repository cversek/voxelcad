# Wedges, Slots and Screw Holes

There is no wedge, prism or slot among the shapes. They are cut or joined from boxes, cylinders and cones, and anything with a flat outline can be extruded. A wall bracket shows how:

![A wall bracket with a rib, two countersunk holes and a slot](../pr_images/wall_bracket.png)

```python
from voxelcad import Cube, Cylinder, ENV

ENV.voxel_size = 0.25

wall = Cube([40, 4, 30])        # the back at y=0, the room at y=4
shelf = Cube([40, 25, 4])

# A rib: a box, less what lies above its slope
rib = Cube([3, 20, 20]).translate([18.5, 0, 0])
above = Cube([10, 40, 40]).translate([-5, -20, 0])      # all that is above z=0
above = above.rotate_x(-45).translate([20, 11, 11])     # now above y + z = 22
rib = rib - above

# A hole of 4.5 mm with a countersink of 9 mm, made upright and turned
hole = (Cylinder(h=12, r=2.25, center=True)
        | Cylinder(h=5.5, r1=0, r2=5.5).translate([0, 0, -0.5]))
hole = hole.rotate_x(-90)                               # its top to the room, +y

# A slot with round ends, 5 mm wide and 15 mm long
slot = (Cylinder(h=12, r=2.5, center=True).translate([0, -5, 0])
        | Cylinder(h=12, r=2.5, center=True).translate([0, 5, 0])
        | Cube([5, 10, 12], center=True)).translate([31, 14.5, 2])

bracket = ((wall | shelf | rib)
           - hole.translate([8, 0, 18]) - hole.translate([32, 0, 18]) - slot)
bracket.export("bracket.stl", exact=True, mc_stride=1)
```

- **The rib.** Think of the cutter as everything above the floor, `z > 0`. Turn the floor to the slope you want, then move it to a point that the slope goes through. Make it larger than what it cuts.
- **The countersink** is a cone that is a little too long: 5.5 mm at its top, and 4.5 mm where it meets the wall. A cutter that ends exactly on a face can leave a skin of one voxel.
- **Which way it turns.** `rotate_x(90)` takes +y to +z. So `rotate_x(-90)` lays what stands upright along +y, and `rotate_x(90)` along -y. See [Transforms](transforms.md#which-way-it-turns).
- **`exact=True`** gives [flat faces and sharp edges](exporting.md#exact-faces).

## Any Flat Outline

A wedge, a star, a gasket: give the corners, and PyVista makes a closed mesh of them. An outline inside another is a hole.

```python
import numpy as np
import pyvista as pv
from voxelcad import VoxelModel

def extrude(outlines, height):
    """Closed mesh from outlines [[x, y], ...], each ending where it begins."""
    lines = pv.merge([pv.MultipleLines(np.insert(outline, 2, 0, axis=1))
                      for outline in outlines])
    return lines.triangulate_contours().extrude([0, 0, height], capping=True)

wedge = extrude([[[0, 0], [14, 0], [0, 14], [0, 0]]], 3)
rib = VoxelModel.from_mesh(wedge, voxel_size=0.1)       # 14 x 14 x 3 mm
rib.export("wedge.stl", mc_stride=1)
```

What comes out of `from_mesh` is voxels and no shape, so turn and scale [the mesh](importing.md#scale-and-turn-it-first), and `exact=True` leaves it as it is. A wedge cut from boxes has the better faces.
