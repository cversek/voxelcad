"""Distance field for a surface a given distance inside or outside a part."""
import numpy as np

from voxelcad.threads import thread_limit

#: Field steps per sample, along the axis with the nearest ones.
STEPS_PER_SAMPLE = 32
#: Steps that a sample along any other axis may take.  Where a voxel is longer
#: than four times its width there are fewer steps: int8 ends at 127, and a
#: surface between two samples that are both cut off there would lie halfway.
MOST_STEPS = 126
#: Distances between samples can be this far off, in samples; nearer than that
#: to the moved surface they are measured to the mesh.
NEAR_SAMPLES = 3


def need_scipy():
    try:
        import scipy.ndimage, scipy.spatial  # noqa: E401,F401
    except ImportError:
        raise ImportError(
            "An offset surface (isovalue other than 0) needs scipy. "
            "Install it: pip install scipy") from None


def smooth_samples(V, kernel, stride, filter_first=False):
    """What the kernel fused_scale_convolve returns, where it is missing.

    Every stride-th voxel, +1 filled and -1 empty, smoothed by an int8 kernel,
    with a border of one empty sample.  With filter_first all voxels are
    smoothed, and every stride-th result is kept, scaled to int8.
    """
    need_scipy()
    from scipy.ndimage import convolve
    every, empty = np.s_[::stride, ::stride, ::stride], -128
    samples = np.where(V if filter_first else V[every], 1, -1).astype(np.int32)
    field = convolve(samples, kernel.astype(np.int32), mode='constant',
                     cval=-1)
    if filter_first:
        # Scaled so that no sum is cut off, and never 0
        full = int(np.abs(kernel.astype(np.int64)).sum())

        def scaled(size):
            return np.maximum((size * 254 + full) // (2 * full), 1)

        field = field[every]
        field = np.where(field > 0, 1, -1) * scaled(np.abs(field))
        empty = -int(scaled(int(kernel.sum(dtype=np.int64))))
    return np.pad(np.clip(field, -128, 127).astype(np.int8), 1,
                  constant_values=empty)


def _on_surface(verts, faces):
    """Points spread over a mesh: corners, and middles of edges and faces."""
    a, b, c = (verts[faces[:, k]] for k in range(3))
    return np.concatenate([verts, (a + b + c) / 3,
                           (a + b) / 2, (b + c) / 2, (c + a) / 2])


def offset_field(inside, spacing, distance, verts, faces):
    """Int8 field that is zero on the surface moved inward by `distance`.

    The distances are Euclidean and measured to the surface itself, so a
    slanted wall moves as far as a straight one.  Distances between samples
    would be up to half a sample off, more on slanted walls than on straight
    ones; here they only tell which samples lie near the moved surface.

    `inside` must come from the same samples as the mesh.  The voxels won't
    do: a filled voxel just past a corner that smoothing rounded off would
    leave a crumb there, and a wall too thin for the mesh would come back.

    Args:
        inside: bool, the samples the mesh encloses.
        spacing: distances between samples, three numbers.
        distance: how far to move, in the units of the part; negative moves
            the surface outward.
        verts, faces: triangle mesh of the part, the first sample at 0.

    Returns:
        (field, room): the field with a border of one empty sample, and the
        samples added before each axis to make room for growth.  No sample is
        exactly 0: a surface through a sample has triangles of no width there,
        and marching cubes can leave it open.
    """
    need_scipy()
    from scipy.ndimage import distance_transform_edt
    from scipy.spatial import cKDTree
    spacing = np.asarray(spacing, dtype=np.float64)
    room = np.ceil(max(0.0, -distance) / spacing + 1).astype(int)
    inside = np.pad(inside, [(r, r) for r in room])
    if not inside.any() or len(faces) == 0:
        return np.full(np.array(inside.shape) + 2, -127, np.int8), room
    signed = distance_transform_edt(inside, sampling=spacing).astype('float32')
    signed -= distance_transform_edt(~inside, sampling=spacing)
    # Near the moved surface, the distance to the mesh in place of that
    near = np.abs(signed - distance) < NEAR_SAMPLES * spacing.max()
    at = np.argwhere(near)
    if len(at):
        tree = cKDTree(_on_surface(np.asarray(verts, np.float64), faces))
        signed[near] = np.copysign(
            tree.query((at - room) * spacing, workers=thread_limit() or -1)[0],
            signed[near])
    field = (signed - distance) * min(STEPS_PER_SAMPLE / spacing.min(),
                                      MOST_STEPS / spacing.max())
    field = np.clip(np.rint(field), -127, 127).astype(np.int8)
    field[field == 0] = 1
    return np.pad(field, 1, constant_values=-127), room
