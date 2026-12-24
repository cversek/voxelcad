"""Compare an exported mesh with the filled voxels it was made from.

The mesh is sampled every `mc_stride` voxels and smoothed, so a wall of a few
voxels can vanish or come out as lace.  Two numbers show it, and the kernels
collect both while they mesh:

- the mesh volume against the volume of the filled voxels: a part that is
  mostly thin walls;
- the lost voxels, filled voxels with no mesh in their own cell of the
  sampling grid or in a cell next to it: a thin wall anywhere, also on a big
  solid whose total volume hardly changes.  A sharp edge loses a few along its
  length and a wall many in one place, so the fullest block of 8 x 8 x 8 cells
  decides, not the total.

What neither sees, on a big solid: a thin wall that turns to lace (there is
mesh near every voxel), and a single lost post one voxel thick.
"""
import os
import sys
import warnings

import numpy as np

#: Warn when the mesh holds less than this share of the filled volume ...
VOLUME_LOW = 0.5
#: ... or more than this.  Solids 8 or more samples thick measured 0.51 to 1.13
#: over all strides (one small tilted pyramid 0.45, at stride 3), and whole
#: walls and rods of 4 or more voxels 0.43 to 1.35 at the default stride.
VOLUME_HIGH = 1.5
#: Below this share the mesh is as good as gone.
VOLUME_GONE = 0.05
#: Lost voxels allowed in one block of 8 x 8 x 8 cells, in cells of stride^3
#: voxels.  At the default stride whole lattices measured up to 6.3 (where a
#: wall is cut to a feather edge) and sharp edges of 15 degrees up to 6.  A
#: lost wall one voxel thick has 12 to 32, a lost post of 2 x 2 voxels 8.
LOST_CELLS_IN_BLOCK = 7.0


def lost_allowed(stride):
    """Lost voxels in one block that do not count as a missing wall.

    At stride 1 a cell is one voxel, and an edge loses more cells (10), a wall
    64 of them; so the limit is doubled there.
    """
    return LOST_CELLS_IN_BLOCK * stride**2 * max(stride, 2)


class ThinWallWarning(UserWarning):
    """The mesh misses part of the solid, most likely its thin walls."""


def mesh_volume(verts, faces):
    """Volume enclosed by a triangle mesh."""
    if len(faces) == 0:
        return 0.0
    v = np.asarray(verts, dtype=np.float64)
    v = v - v.mean(axis=0)
    a, b, c = (v[np.asarray(faces)[:, i]] for i in range(3))
    return float(np.einsum('ij,ij->i', a, np.cross(b, c)).sum() / 6.0)


def field_stats(V, field, stride, isovalue=0.0):
    """Count filled and lost voxels from a whole sampled field.

    NumPy counterpart of the count inside the fused kernels.  `field` holds
    every stride-th voxel, with or without a border of one empty sample.
    """
    inside = np.asarray(field) > isovalue
    shape = tuple(-(-n // stride) for n in V.shape)
    if inside.shape == shape:
        inside = np.pad(inside, 1)
    # reach[p] = an inside sample in padded p .. p + 3, on all three axes
    reach = np.pad(inside, (0, 3))
    for axis in range(3):
        r = np.moveaxis(reach, axis, 0)
        r[:-3] = r[:-3] | r[1:-2] | r[2:-1] | r[3:]
    near = np.ix_(*(np.arange(n) // stride for n in V.shape))
    lost = V & ~reach[near]
    block = lost
    for axis, n in enumerate(V.shape):
        block = np.add.reduceat(
            block, np.arange(0, n, 8 * stride), axis=axis, dtype=np.int64)
    # Fullest block, the first one in z, y, x order as in the kernels
    at = np.unravel_index(np.argmax(block.T), block.T.shape)[::-1]
    return {'filled_voxels': int(np.count_nonzero(V)),
            'lost_voxels': int(np.count_nonzero(lost)),
            'lost_in_block': int(block[at]),
            'block': tuple(int(i) for i in at)}


def _caller_stacklevel():
    """stacklevel that names the first frame outside this package."""
    here = os.path.dirname(os.path.abspath(__file__)) + os.sep
    level, frame = 1, sys._getframe(1)
    while frame.f_back is not None and os.path.abspath(
            frame.f_code.co_filename).startswith(here):
        frame, level = frame.f_back, level + 1
    return level


def warn_if_lost(stats, grid, stride):
    """Emit a ThinWallWarning if the mesh misses part of the solid."""
    filled, lost = stats['filled_voxels'], stats['lost_voxels']
    if filled == 0:
        return
    voxel = grid.voxel_size_vector.astype('float64')
    solid = filled * float(np.prod(voxel))
    ratio = stats['volume'] / solid
    numbers = (f"the mesh encloses {stats['volume']:.4g} cubic units, the "
               f"filled voxels {solid:.4g} ({100 * ratio:.3g}%)")
    if stats['volume'] <= 0.0:
        what = (f"The mesh is empty: all {filled} filled voxels "
                f"({solid:.4g} cubic units) are lost")
    elif ratio < VOLUME_GONE:
        what = f"There is almost nothing left of this part: {numbers}"
    elif ratio < VOLUME_LOW:
        what = f"The mesh holds less than half of this part: {numbers}"
    elif stats['lost_in_block'] > lost_allowed(stride):
        # Middle of the block, in the coordinates of the part
        x, y, z = (
            min(lim[0] + (i + 0.5) * 8 * stride * d, lim[1]) for lim, i, d in
            zip((grid.xlim, grid.ylim, grid.zlim), stats['block'], voxel))
        what = (f"Part of the solid is missing from the mesh: {lost} of "
                f"{filled} filled voxels have no mesh near them, most of all "
                f"around ({x:.4g}, {y:.4g}, {z:.4g})")
    elif ratio > VOLUME_HIGH:
        what = f"Walls come out thicker than drawn: {numbers}"
    else:
        return

    size = f"{float(np.max(grid.voxel_size)):.3g}"
    if stride > 1:
        advice = (f"The mesh samples every {stride} voxels (mc_stride="
                  f"{stride}), and a wall needs about {2 * stride} voxels to "
                  f"come out whole. Use mc_stride=1, or a voxel_size smaller "
                  f"than {size}.")
    else:
        advice = (f"A wall needs about 2 voxels to come out whole. Use a "
                  f"voxel_size smaller than {size}.")
    warnings.warn(f"{what}. {advice}", ThinWallWarning,
                  stacklevel=_caller_stacklevel())
