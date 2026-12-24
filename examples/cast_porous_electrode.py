"""Porous electrode head for silver casting: from a model to a mesh a caster accepts.

A gyroid lattice on a solid base with a stem.  The part goes through what a
caster would send it back for, in this order:

1. walls: take away what is thinner than the metal allows, check the rest
   against the caster's rules, and thicken the lattice until it passes;
2. plaster: can the mould plaster fill the pores?
3. texture: a fine relief, for more surface;
4. a closed mesh in a file that is small enough, checked once more.

Usage:
    python cast_porous_electrode.py
"""
from voxelcad import Cylinder, GyroidCube
from voxelcad.mesh_3mf import save_3mf
from voxelcad.mesh_repair import save_stl, watertight_to_budget
from voxelcad.mesh_texture import Tier, displace_texture
from voxelcad.mfg import (SHAPEWAYS_STERLING_SILVER, lint, open_thin_walls,
                          plaster_flow_check, pore_stats)
from voxelcad.voxel_model import VoxelModel

VOXEL = 0.1             # mm: eight voxels across the thinnest wall

RULES = SHAPEWAYS_STERLING_SILVER
MIN_WALL = 0.8          # mm: the caster takes walls of 0.6, but wires only from 0.8
PLASTER = 0.5           # mm: grains, and the film they leave
MAX_MB = 5

HEAD_R, HEAD_H = 5, 7
BASE_H = 1.2
STEM_R, STEM_H = 1.5, 5


def head(band):
    """The lattice, with walls where the gyroid's value lies within +-band."""
    envelope = Cylinder(h=HEAD_H, r=HEAD_R, voxel_size=VOXEL)
    gyroid = GyroidCube([2 * HEAD_R, 2 * HEAD_R, HEAD_H], lattice_param=[0.2] * 3,
                        thresh1=-band, thresh2=band, center=True, voxel_size=VOXEL)
    return envelope & gyroid.translate([0, 0, HEAD_H / 2]), envelope


def with_stem(lattice):
    # Each piece goes a little into the next: faces that only touch don't join
    base = Cylinder(h=BASE_H, r=HEAD_R, voxel_size=VOXEL).translate([0, 0, 0.2 - BASE_H])
    stem = Cylinder(h=STEM_H, r=STEM_R, voxel_size=VOXEL).translate([0, 0, 0.4 - BASE_H - STEM_H])
    return lattice | base | stem


def castable_part(bands=(0.3, 0.5, 0.7, 0.85)):
    """The first part that the caster's rules let through."""
    for band in bands:
        lattice, envelope = head(band)
        part = with_stem(lattice)
        opened, walls = open_thin_walls(part, None, min_wall=MIN_WALL)
        castable = VoxelModel(grid=part.grid, voxel_data=opened)
        left, piece = walls['retained_fraction'], walls['largest_component_fraction']
        print(f"walls      band {band}: {left:.0%} of the metal is left without what is thinner "
              f"than {MIN_WALL} mm, {piece:.0%} of that in one piece")
        # Both: a lattice can go altogether, and the base and stem are one piece still
        if left < 0.9 or piece < 0.99:
            continue
        report = lint(castable.render_surface_mesh(mc_stride=1), RULES)
        print(f"           {report['min wall'].found}; wires {report['wire'].found}")
        if report.passed:
            return castable, envelope
    raise SystemExit("No band gives a part that the rules let through")


def main(name="porous_electrode"):
    castable, envelope = castable_part()

    flow = plaster_flow_check(castable, envelope, None, plaster_dia=PLASTER)
    pores = pore_stats(castable, envelope)
    print(f"plaster    {flow['trapped_pct']:.1f}% of the pores out of reach; "
          f"the typical pore is {pores['median']:.1f} mm wide")

    plain = castable.render_surface_mesh(mc_stride=1, cache=False)
    relief = displace_texture(plain, [Tier(period=0.4, amplitude=0.08)])
    print(f"texture    surface {plain.area:.0f} mm2, with the relief {relief.area:.0f} mm2")

    mesh = watertight_to_budget(relief, max_mb=MAX_MB)
    print(lint(mesh, RULES))
    save_stl(mesh, name + ".stl")
    save_3mf(mesh, name + ".3mf")       # the same mesh, and it knows its millimetres
    return mesh


if __name__ == "__main__":
    main()
