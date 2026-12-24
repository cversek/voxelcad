"""Distance field for a surface a given distance inside or outside a part."""
import numpy as np

#: Field steps per sample: int8 then holds the samples on both sides of the
#: surface, whose edges can be long where a voxel is not a cube.
STEPS_PER_SAMPLE = 32


def _on_surface(verts, faces):
    """Points spread over a mesh: corners, and middles of edges and faces."""
    a, b, c = (verts[faces[:, k]] for k in range(3))
    return np.concatenate([verts, (a + b + c) / 3,
                           (a + b) / 2, (b + c) / 2, (c + a) / 2])


def offset_field(V, voxel_size, stride, distance, verts, faces):
    """Int8 field that is zero on the surface moved inward by `distance`.

    The distances are Euclidean and measured to the surface itself, so a
    slanted wall moves as far as a straight one.  Distances between voxels
    would be up to half a voxel off, more on slanted walls than on straight
    ones; here they only tell which samples lie near the moved surface, and
    on which side of the part a sample is.

    Args:
        V: bool volume.
        voxel_size: voxel edge lengths, three numbers.
        stride: keep every stride-th voxel.
        distance: how far to move, in the units of the part; negative moves
            the surface outward.
        verts, faces: triangle mesh of the part, the volume's corner at 0.

    Returns:
        (field, room): the sampled field with a border of one empty sample,
        and the voxels added before each axis to make room for growth.
    """
    try:
        from scipy.ndimage import distance_transform_edt
        from scipy.spatial import cKDTree
    except ImportError:
        raise ImportError(
            "An offset surface (isovalue other than 0) needs scipy. "
            "Install it: pip install 'voxelcad[viz]'") from None
    voxel = np.asarray(voxel_size, dtype=np.float64)
    # Whole samples, so that the same voxels are sampled as without an offset
    room = stride * np.ceil(
        (max(0.0, -distance) / voxel + 1) / stride).astype(int)
    V = np.pad(V, [(r, r) for r in room])
    sampled = np.s_[::stride, ::stride, ::stride]
    if not V.any() or len(faces) == 0:
        return np.full(np.array(V[sampled].shape) + 2, -127, np.int8), room
    signed = np.where(
        V[sampled], distance_transform_edt(V, sampling=voxel)[sampled],
        -distance_transform_edt(~V, sampling=voxel)[sampled])
    # Near the moved surface, the distance to the mesh in place of that
    sample = stride * voxel
    near = np.abs(signed - distance) < 2 * sample.max() + voxel.max()
    at = np.argwhere(near)
    if len(at):
        centers = (at * stride - room + 0.5) * voxel
        tree = cKDTree(_on_surface(np.asarray(verts, np.float64), faces))
        signed[near] = np.copysign(
            tree.query(centers, workers=-1)[0], signed[near])
    field = (signed - distance) * (STEPS_PER_SAMPLE / sample.min())
    field = np.clip(np.rint(field), -127, 127).astype(np.int8)
    return np.pad(field, 1, constant_values=-127), room
