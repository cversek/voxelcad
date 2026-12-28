"""
VoxelCAD fused evaluate-and-pack kernels.

Provides Cython+OpenMP accelerated geometry evaluation with direct bit-packing.
Without them the shapes are evaluated by their _render_numpy().

Usage:
    from voxelcad._kernels import CYTHON_AVAILABLE
    from voxelcad._kernels import evaluate_and_pack_gyroid  # None if unavailable

Users read the state with voxelcad.ENV.kernel_status().
"""

from voxelcad._kernels import _build_help

try:
    # Another version may have the same functions with other arguments, and
    # would fail in the middle of an export
    _build_help.check_kernels()
    from ._fused_parallel import (
        evaluate_and_pack_cube,
        evaluate_and_pack_sphere,
        evaluate_and_pack_cylinder,
        evaluate_and_pack_gyroid,
        evaluate_and_pack_wiggly_gyroid,
        evaluate_and_pack_hyperwiggly_gyroid,
        resample_and_pack,
        compute_sdf_cdt,
        convolve_sdf_spatial,
        fused_scale_convolve,
        sweep_mc_mesh,
        fused_stl_export,
        fused_mesh_export,
        connected_labels,
        thin_in_blocks,
        lowest_along_axis,
        _detect_p_cores,
        _get_optimal_threads,
    )
    from ._decimate import collapse_edges
    CYTHON_AVAILABLE = True
    KERNEL_IMPORT_ERROR = None
except Exception as exc:
    # Not only ImportError: a kernel built for another numpy raises ValueError
    # or RuntimeError. The reason is kept for kernel_error() and ENV.
    CYTHON_AVAILABLE = False
    KERNEL_IMPORT_ERROR = _build_help.explain_import_error(exc)
    # Kernel function references: None when unavailable. All of them, since a
    # kernel that lacks one fails halfway through the import above.
    evaluate_and_pack_cube = None
    evaluate_and_pack_sphere = None
    evaluate_and_pack_cylinder = None
    evaluate_and_pack_gyroid = None
    evaluate_and_pack_wiggly_gyroid = None
    evaluate_and_pack_hyperwiggly_gyroid = None
    resample_and_pack = None
    compute_sdf_cdt = None
    convolve_sdf_spatial = None
    fused_scale_convolve = None
    sweep_mc_mesh = None
    fused_stl_export = None
    fused_mesh_export = None
    connected_labels = None
    thin_in_blocks = None
    collapse_edges = None
    lowest_along_axis = None


def build_advice():
    """Why the kernel is missing, what a build lacks, and the build command."""
    missing = _build_help.find_missing()
    lines = [f"Reason: {KERNEL_IMPORT_ERROR}"]
    if missing:
        lines.append(f"Missing for a build: {', '.join(missing)}")
    else:
        lines.append(f"A build seems to lack nothing here (C compiler: "
                     f"{_build_help.find_compiler()})")
    lines.append(f"Build it with:\n    {_build_help.build_command()}")
    return "\n".join(lines)


def kernel_error(what, instead=None):
    """RuntimeError for a feature that has no fallback without the kernel."""
    text = (f"{what} needs VoxelCAD's compiled kernel, which is not "
            f"available.\n{build_advice()}")
    if instead:
        text += f"\n{instead}"
    return RuntimeError(text)


def compute_cdt_field(packed, rx, ry, rz, stride=1, voxel_size=None):
    """Distance of each sample from the surface: positive inside, negative
    outside.  Needs scipy, and not the compiled kernel.

    The name is from a time when it counted steps, and gave slanted distances
    too short and none above 127.

    Args:
        packed: F-order packed binary volume (uint8).
        rx, ry, rz: Full-resolution grid dimensions.
        stride: Subsample factor (default 1).
        voxel_size: One size or three, in mm. If None, distances are in voxels.

    Returns:
        np.ndarray[float32]: the distances, shape
        (ceil(rx/stride)+2, ceil(ry/stride)+2, ceil(rz/stride)+2).
    """
    import numpy as np
    from scipy.ndimage import distance_transform_edt
    V = np.unpackbits(packed, count=rx * ry * rz).view(bool).reshape(
        (rx, ry, rz), order='F')[::stride, ::stride, ::stride]
    V = np.pad(V, 1)
    if not V.any():
        return np.full(V.shape, -np.inf, dtype=np.float32)
    step = np.broadcast_to(1.0 if voxel_size is None else voxel_size,
                           3).astype(float) * stride
    field = distance_transform_edt(V, step).astype(np.float32)
    field -= distance_transform_edt(~V, step).astype(np.float32)
    # Up to the nearest sample on the other side; the surface is halfway
    field -= np.where(V, 0.5, -0.5).astype(np.float32) * np.float32(step.min())
    return field


__all__ = [
    'CYTHON_AVAILABLE',
    'KERNEL_IMPORT_ERROR',
    'build_advice',
    'kernel_error',
    'compute_cdt_field',
    'evaluate_and_pack_cube',
    'evaluate_and_pack_sphere',
    'evaluate_and_pack_cylinder',
    'evaluate_and_pack_gyroid',
    'evaluate_and_pack_wiggly_gyroid',
    'evaluate_and_pack_hyperwiggly_gyroid',
    'resample_and_pack',
    'compute_sdf_cdt',
    'convolve_sdf_spatial',
    'fused_scale_convolve',
    'sweep_mc_mesh',
    'fused_stl_export',
    'fused_mesh_export',
    'connected_labels',
    'thin_in_blocks',
    'collapse_edges',
]
