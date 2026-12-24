"""Porous electrode head for silver casting: from a model to a mesh a caster accepts.

A gyroid lattice on a solid base with a stem.  The part goes through what a
caster would send it back for, in this order:

1. walls: take away what is thinner than the metal allows, and thicken the
   lattice if that takes too much;
2. plaster: can the mould plaster fill the pores?
3. texture: a fine relief, for more surface;
4. a closed mesh in a file that is small enough.

Usage:
    python cast_porous_electrode.py
"""
from voxelcad import Cylinder, GyroidCube
from voxelcad.mesh_3mf import save_3mf
from voxelcad.mesh_repair import closure_report, save_stl, stl_bytes, watertight_to_budget
from voxelcad.mesh_texture import Tier, displace_texture
from voxelcad.mfg import open_thin_walls, plaster_flow_check, pore_stats
from voxelcad.voxel_model import VoxelModel

VOXEL = 0.1             # mm: six voxels across the thinnest wall

# What the caster asks for
MIN_WALL = 0.6          # mm
PLASTER = 0.5           # mm: grains, and the film they leave
MAX_MB = 5

HEAD_R, HEAD_H = 5, 7
BASE_H = 1.2
STEM_R, STEM_H = 1.5, 5


def head(band):
    """The lattice, with walls where the gyroid's value lies within +-band."""
    envelope = Cylinder(h=HEAD_H, r=HEAD_R, voxel_size=VOXEL)
    gyroid = GyroidCube([2 * HEAD_R, 2 * HEAD_R, HEAD_H], lattice_param=[0.35] * 3,
                        thresh1=-band, thresh2=band, center=True, voxel_size=VOXEL)
    return envelope & gyroid.translate([0, 0, HEAD_H / 2]), envelope


def with_stem(lattice):
    # Each piece goes a little into the next: faces that only touch don't join
    base = Cylinder(h=BASE_H, r=HEAD_R, voxel_size=VOXEL).translate([0, 0, 0.2 - BASE_H])
    stem = Cylinder(h=STEM_H, r=STEM_R, voxel_size=VOXEL).translate([0, 0, 0.4 - BASE_H - STEM_H])
    return lattice | base | stem


def castable_part(bands=(0.4, 0.55, 0.7)):
    """The first part whose walls survive when everything under MIN_WALL goes."""
    for band in bands:
        lattice, envelope = head(band)
        part = with_stem(lattice)
        opened, walls = open_thin_walls(part, None, min_wall=MIN_WALL)
        left, piece = walls['retained_fraction'], walls['largest_component_fraction']
        print(f"walls      band {band}: {left:.0%} of the metal is left without what is thinner "
              f"than {MIN_WALL} mm, {piece:.0%} of that in one piece")
        # Both: a lattice can go altogether, and the base and stem are one piece still
        if left > 0.9 and piece > 0.99:
            return VoxelModel(grid=part.grid, voxel_data=opened), envelope
    raise SystemExit("No band gives walls that are thick enough")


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
    closed = closure_report(mesh)
    print(f"mesh       {mesh.n_cells} triangles, {stl_bytes(mesh.n_cells) / 1e6:.1f} MB, "
          f"{'closed' if closed['watertight'] else 'OPEN'}")
    save_stl(mesh, name + ".stl")
    save_3mf(mesh, name + ".3mf")       # the same mesh, and it knows its millimetres
    return mesh


if __name__ == "__main__":
    main()
