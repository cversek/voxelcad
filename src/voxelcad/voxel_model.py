import os, time
from dataclasses import dataclass, field
from typing import OrderedDict, List, Dict, Any, Optional, Tuple
import numpy as np
import pyvista as pv

import voxelcad.environment as ENV

from voxelcad.debug import create_logger, currentframe, DEBUG_TAG, DEBUG_EMBED, MEMORY_USAGE, TIMING_START, TIMING_END
LOGGER = create_logger(__name__)

from voxelcad.mesh_check import (check_mesh, field_stats, left_out_stats,
                                 mesh_volume, voxel_size_text)
from voxelcad.mesh_fill import fill
from voxelcad.mesh_repair import decimate, largest_piece, save_stl
from voxelcad.mesh_3mf import read_3mf, save_3mf
from voxelcad.offset import need_scipy, offset_field, smooth_samples
from voxelcad.voxel_grid import VoxelGrid, UniformGrid


@dataclass
class LeafNode:
    """A leaf in the CSG tree with its grid info."""
    model: Any  # VoxelModel subclass
    grid: 'VoxelGrid'


@dataclass
class ExecutionPlan:
    """Query plan for CSG tree execution.

    All leaves render on a common grid via render_on_grid(),
    then results are combined with byte-level bitwise ops.
    """
    leaves: List[LeafNode] = field(default_factory=list)
    operations: List[Tuple[str, int, int]] = field(default_factory=list)
    common_grid: Optional['VoxelGrid'] = None

    def __repr__(self):
        return (f"ExecutionPlan(leaves={len(self.leaves)}, "
                f"common_grid={'set' if self.common_grid else 'None'})")


def _warn_empty(filename, model):
    import warnings
    text = f"The part is empty: {filename} holds no triangles"
    if model.voxel_data is not None and not model._unpack_volume().any():
        size = model.grid.voxel_size
        text += (f". None of its voxels is filled: either there is nothing, "
                 f"or it is all too thin to reach the middle of a voxel "
                 f"(voxel_size={voxel_size_text(size)}). A wall or rod needs "
                 f"voxels of half its thickness or less; try voxel_size="
                 f"{voxel_size_text(size, 4)}")
    warnings.warn(text, stacklevel=3)


#: A filter that changes nothing, for a field that is smooth already
_AS_IT_IS = np.ones((1, 1, 1), dtype=np.int8)


def _filters_first(filter_first, method, isovalue, mc_stride, cutoff):
    """Whether to smooth all voxels first.  None is yes, where that can be done;
    it makes no difference if every voxel is kept, or without a filter."""
    if filter_first is None:
        filter_first = method != 'cdt' or isovalue != 0.0
    elif filter_first and method == 'cdt' and isovalue == 0.0:
        raise ValueError("filter_first=True smooths the voxels, and "
                         "method='cdt' a distance field: use method='auto'")
    return bool(filter_first) and mc_stride > 1 and cutoff > 0


def _marching_cubes(scalar_field, spacing, origin, isovalue=0.0):
    """Surface of a sampled field, as PyVista PolyData."""
    from voxelcad._kernels import sweep_mc_mesh as _cython_mc
    ox, oy, oz = origin
    if _cython_mc is not None:
        LOGGER.info(f"\tCython sweep-plane MC (isovalue={isovalue})...")
        verts, faces = _cython_mc(
            np.ascontiguousarray(scalar_field),
            spacing[0], spacing[1], spacing[2],
            ox=ox, oy=oy, oz=oz, isovalue=isovalue)
        if faces.shape[0] == 0:
            return pv.PolyData()
        return pv.PolyData(verts, np.column_stack([
            np.full(faces.shape[0], 3, dtype=np.int32), faces]))
    LOGGER.info(f"\tVTK contour (isovalue={isovalue})...")
    ugrid = UniformGrid()
    ugrid.dimensions = np.array(scalar_field.shape)
    ugrid.spacing = spacing
    ugrid.origin = (ox, oy, oz)
    ugrid.point_data['scalar_field'] = scalar_field.ravel(order='F')
    return ugrid.contour([isovalue], scalars='scalar_field')


def _check_shape(voxel_data, shape, grid):
    """Refuse voxels that would be read as another part than they are."""
    if voxel_data.dtype == np.bool_:
        shape = voxel_data.shape
    elif voxel_data.ndim > 1:
        raise TypeError(f"voxel_data must be a boolean array, not "
                        f"{voxel_data.dtype}: give data.astype(bool), or "
                        f"data > level")
    if grid is None or shape is None:
        return
    want = tuple(int(n) for n in grid.res_vector)
    if tuple(shape) != want:
        raise ValueError(
            f"voxel_data of shape {tuple(shape)} does not fit a grid of {want} "
            f"voxels. A combined part (a & b, a - b) gets its grid when it is "
            f"rendered: call part.render_volume() before you take part.grid.")


def _check_options(isovalue, lowpass_cutoff, lowpass_order, target_reduction,
                   mc_stride):
    """Refuse what would give a wrong part, or none, without a word."""
    if not np.isfinite(isovalue):
        raise ValueError(f"isovalue is a distance, not {isovalue}")
    if not 0 <= lowpass_cutoff <= 0.5:
        raise ValueError(f"lowpass_cutoff is from 0 (no filter) to 0.5, got "
                         f"{lowpass_cutoff}")
    if not 1 <= lowpass_order < np.inf:
        raise ValueError(f"lowpass_order is a number from 1 on, got "
                         f"{lowpass_order}")
    if not 0 <= target_reduction < 1:
        raise ValueError(f"target_reduction is the share of triangles to "
                         f"remove, from 0 to less than 1, got "
                         f"{target_reduction}")
    if mc_stride < 1 or mc_stride != int(mc_stride):
        raise ValueError(f"mc_stride is a whole number from 1 on, got "
                         f"{mc_stride}")


def _reduced(mesh, target_reduction):
    """decimate(), and a warning when that cost the shape or fell short."""
    small = decimate(mesh, target_reduction)
    wanted = max(4, round(mesh.n_cells * (1 - target_reduction)))
    change = small.volume / mesh.volume - 1 if mesh.volume else 0.0
    said = []
    if small.n_cells > 1.01 * wanted + 2:
        said.append(f"{small.n_cells} triangles are left, not {wanted}: every "
                    f"piece, cavity and hole keeps a few")
    if abs(change) > 0.05:
        said.append(f"the volume went from {mesh.volume:.4g} to "
                    f"{small.volume:.4g}")
    if said:
        import warnings
        warnings.warn(f"target_reduction={target_reduction:g} is too much for "
                      f"this part: {', and '.join(said)}. Use a smaller one.",
                      stacklevel=3)
    return small


class VoxelModel:
    # What the mesh in pv_surf was made with, see render_surface_mesh()
    _surf_cache = {}

    def __init__(self,
                 grid = None,
                 voxel_data = None,
                 _voxel_shape = None,
                 surface_data = None,
                 mesh_data = None,
                 pv_vol = None,
                 pv_surf = None,
                 ):
        self.grid = grid
        if voxel_data is not None:
            _check_shape(voxel_data, _voxel_shape, grid)
        # Auto-pack bool arrays for 8x storage reduction (F-order: Z-slices contiguous)
        if voxel_data is not None and voxel_data.dtype == np.bool_:
            self._voxel_shape = voxel_data.shape
            self.voxel_data = np.packbits(voxel_data.ravel(order='F'), bitorder='big')
        else:
            self.voxel_data   = voxel_data
            self._voxel_shape = _voxel_shape
        self.surface_data = surface_data
        self.mesh_data    = mesh_data
        self.pv_vol       = pv_vol
        self.pv_surf      = pv_surf

    @classmethod
    def from_mesh(cls, mesh, voxel_size=None, grid=None):
        """A part from a closed surface, such as an STL file, to edit or combine.

        A voxel is filled when its center is inside.  Cavities stay empty, and
        solids that overlap become one.  Detail finer than a voxel is lost.

        Args:
            mesh: PyVista PolyData, or the name of a .3mf file or of one
                PyVista reads (.stl, .ply, .obj). In mm; a 3MF file says its
                unit. It must be closed.
            voxel_size: As for the primitives: one size or three, by default
                the global one.
            grid: A VoxelGrid to fill, in place of the box of the mesh with an
                empty voxel all round.
        """
        if isinstance(mesh, (str, os.PathLike)):
            name = os.fspath(mesh)
            is_3mf = os.path.splitext(name)[1].lower() == '.3mf'
            mesh = read_3mf(name) if is_3mf else pv.read(name)
        if grid is None:
            if mesh.n_cells == 0:
                raise ValueError("The mesh has no triangles")
            if not np.isfinite(mesh.points).all():
                raise ValueError("Every point of the mesh must be finite; "
                                 "this one has nan or infinite coordinates")
            size = ENV.voxel_size if voxel_size is None else voxel_size
            pad = np.asarray(size, dtype=float) * np.ones(3)
            low = np.asarray(mesh.points, dtype=float).min(axis=0) - pad
            high = np.asarray(mesh.points, dtype=float).max(axis=0) + pad
            grid = VoxelGrid(*zip(low, high), voxel_size=size)
        elif voxel_size is not None:
            raise TypeError("A grid has its own voxel size: give one or the "
                            "other")
        return cls(grid=grid, voxel_data=fill(mesh, grid),
                   _voxel_shape=tuple(int(n) for n in grid.res_vector))

    def _unpack_volume(self):
        """Unpack stored uint8 data back to bool array with original shape (F-order)."""
        n = int(np.prod(self._voxel_shape))
        return np.unpackbits(self.voxel_data, bitorder='big')[:n].reshape(self._voxel_shape, order='F').view(np.bool_)

    def _unpack_slice(self, k):
        """Extract a single Z-slice from packed storage (F-order: Z-slices contiguous).

        Args:
            k: Z-index of the slice to extract

        Returns:
            2D boolean array of shape (rx, ry)
        """
        rx, ry, rz = self._voxel_shape
        slice_size = rx * ry
        start = k * slice_size
        byte_start = start // 8
        byte_end = (start + slice_size + 7) // 8
        bits = np.unpackbits(self.voxel_data[byte_start:byte_end], bitorder='big')
        bit_offset = start - byte_start * 8
        return bits[bit_offset:bit_offset + slice_size].reshape(rx, ry, order='F').view(np.bool_)

    def _ensure_boundary_padding(self, n=1):
        """Force outermost n voxel layers to 0 in packed data.

        Operates directly on packed bytes — no full-volume unpack.
        Z-faces zeroed via contiguous byte ranges; Y/X-faces via
        vectorized bit operations.
        """
        rx, ry, rz = self._voxel_shape
        if n <= 0 or 2 * n >= min(rx, ry, rz):
            return
        data = self.voxel_data
        rxy = rx * ry
        # --- Z faces: contiguous bit ranges at start/end of packed array ---
        lo_end = n * rxy  # first n slices
        data[:lo_end // 8] = 0
        if lo_end & 7:
            data[lo_end // 8] &= np.uint8(0xFF >> (lo_end & 7))
        hi_start = (rz - n) * rxy  # last n slices
        full_start = (hi_start + 7) // 8
        data[full_start:] = 0
        if hi_start & 7:
            data[hi_start // 8] &= np.uint8((0xFF << (8 - (hi_start & 7))) & 0xFF)
        # --- Y and X faces: vectorized bit clear on non-boundary Z slices ---
        z_inner = np.arange(n, rz - n, dtype=np.int64)
        y_inner = np.arange(n, ry - n, dtype=np.int64)
        x_all = np.arange(rx, dtype=np.int64)
        # Y boundary rows
        y_bnd = np.concatenate([np.arange(n, dtype=np.int64),
                                np.arange(ry - n, ry, dtype=np.int64)])
        Xy, Yy, Zy = np.meshgrid(x_all, y_bnd, z_inner, indexing='ij')
        lin_y = Xy.ravel() + Yy.ravel() * rx + Zy.ravel() * rxy
        # X boundary columns
        x_bnd = np.concatenate([np.arange(n, dtype=np.int64),
                                np.arange(rx - n, rx, dtype=np.int64)])
        Xx, Yx, Zx = np.meshgrid(x_bnd, y_inner, z_inner, indexing='ij')
        lin_x = Xx.ravel() + Yx.ravel() * rx + Zx.ravel() * rxy
        # Apply bit clears
        lin_yx = np.concatenate([lin_y, lin_x])
        byte_idx = (lin_yx >> 3).astype(np.intp)
        bit_mask = np.left_shift(np.uint8(1),
                                 (7 - (lin_yx & 7)).astype(np.uint8))
        np.bitwise_and.at(data, byte_idx, ~bit_mask)

    def render_on_grid(self, grid, M4inv=None):
        """THE unified interface for geometry evaluation.

        Returns packed uint8 array (F-order) representing the model
        evaluated on the given grid coordinates.

        Base class default: nearest-neighbor resampling of existing packed data.
        Primitives override _render_cython/_render_numpy with geometry evaluation.

        Args:
            grid: Target VoxelGrid to evaluate on
            M4inv: Optional 4x4 inverse transform matrix
        """
        # Same-grid shortcut: no work needed
        if M4inv is None and self.voxel_data is not None and self.grid.same_grid(grid):
            return self.voxel_data
        # Dispatch to Cython or NumPy implementation
        if ENV.use_cython:
            return self._render_cython(grid, M4inv)
        return self._render_numpy(grid, M4inv)

    def _render_cython(self, grid, M4inv=None):
        """Cython implementation. Base class: nearest-neighbor resampling.

        Primitives override with geometry-specific Cython kernels.
        """
        from voxelcad._kernels import resample_and_pack
        if resample_and_pack is None:
            import warnings
            if ENV.use_cython:
                warnings.warn(
                    "ENV.use_cython=True but Cython resample_and_pack kernel is not "
                    "available. Falling back to NumPy resampling. "
                    "ENV.kernel_status() tells why and how to build it.",
                    RuntimeWarning, stacklevel=3)
            return self._render_numpy(grid, M4inv)
        src_data = self.render_volume()
        src_rx, src_ry, src_rz = [int(r) for r in self.grid.res_vector]
        src_xcc, src_ycc, src_zcc = self.grid.compute_cell_center_ranges()
        dst_xcc, dst_ycc, dst_zcc = grid.compute_cell_center_ranges()
        return resample_and_pack(
            src_xcc, src_ycc, src_zcc, src_data,
            src_rx, src_ry, src_rz,
            dst_xcc, dst_ycc, dst_zcc, M4inv)

    def _render_numpy(self, grid, M4inv=None):
        """NumPy implementation. Base class: nearest-neighbor resampling.

        Primitives override with geometry-specific NumPy evaluation.
        """
        src_data = self.render_volume()  # ensure source is materialized
        src_rx, src_ry, src_rz = [int(r) for r in self.grid.res_vector]
        # Use cell centers + spacing (matches Cython resample_and_pack)
        src_xcc, src_ycc, src_zcc = self.grid.compute_cell_center_ranges()
        src_x0 = float(src_xcc[0])
        src_y0 = float(src_ycc[0])
        src_z0 = float(src_zcc[0])
        src_dx = float(src_xcc[1] - src_xcc[0]) if src_rx > 1 else 1.0
        src_dy = float(src_ycc[1] - src_ycc[0]) if src_ry > 1 else 1.0
        src_dz = float(src_zcc[1] - src_zcc[0]) if src_rz > 1 else 1.0

        dst_rx, dst_ry, dst_rz = [int(r) for r in grid.res_vector]
        V = np.zeros((dst_rx, dst_ry, dst_rz), dtype='bool')

        for X_2d, Y_2d, z_val, k in grid.iter_slices():
            if M4inv is not None:
                Z_2d = np.full_like(X_2d, z_val)
                Xp = M4inv[0,0]*X_2d + M4inv[0,1]*Y_2d + M4inv[0,2]*Z_2d + M4inv[0,3]
                Yp = M4inv[1,0]*X_2d + M4inv[1,1]*Y_2d + M4inv[1,2]*Z_2d + M4inv[1,3]
                Zp = M4inv[2,0]*X_2d + M4inv[2,1]*Y_2d + M4inv[2,2]*Z_2d + M4inv[2,3]
            else:
                Xp, Yp = X_2d, Y_2d
                Zp = np.full_like(X_2d, z_val)

            # Nearest-neighbor index into source grid (cell-center-based,
            # matches Cython resample_and_pack: (long long)((x-x0)/dx + 0.5))
            I = np.floor((Xp - src_x0) / src_dx + 0.5).astype('int')
            J = np.floor((Yp - src_y0) / src_dy + 0.5).astype('int')
            K_idx = np.floor((Zp - src_z0) / src_dz + 0.5).astype('int')
            valid = ((I >= 0) & (I < src_rx) &
                     (J >= 0) & (J < src_ry) &
                     (K_idx >= 0) & (K_idx < src_rz))
            I_safe = np.where(valid, I, 0)
            J_safe = np.where(valid, J, 0)
            K_safe = np.where(valid, K_idx, 0)

            # Bit lookup in F-order packed array (MSB-first, matching np.packbits)
            lin_idx = I_safe + J_safe * src_rx + K_safe * src_rx * src_ry
            byte_idx = lin_idx >> 3
            bit_idx = 7 - (lin_idx & 7)
            bits = (src_data[byte_idx] >> bit_idx) & 1
            V[:, :, k] = np.where(valid, bits.astype(bool), False)

        return np.packbits(V.ravel(order='F'), bitorder='big')

    def render_volume(self):
        """Render on own grid and cache. Returns packed uint8."""
        if self.voxel_data is not None:
            return self.voxel_data
        if self.grid is None:
            self.construct_grid()
        TIMING_START("render_volume")
        LOGGER.info(f"{self.__class__.__name__} -> render_volume")
        self.voxel_data = self.render_on_grid(self.grid)
        rx, ry, rz = [int(r) for r in self.grid.res_vector]
        self._voxel_shape = (rx, ry, rz)
        TIMING_END("render_volume")
        return self.voxel_data

    def render_uniform_grid(self, volume_scale=255):
        #REF https://docs.pyvista.org/examples/00-load/create-uniform-grid.html
        TIMING_START("render_uniform_grid")
        LOGGER.info(40*"*")
        LOGGER.info(f"{self.__class__} -> super().render_uniform_grid")
        mem0 = MEMORY_USAGE()
        LOGGER.info(f"TOTAL MEMORY USED: {mem0/2**30:0.2f} GB")
        LOGGER.info(40*"-")
        if self.voxel_data is None:
            self.render_volume()
        V = self._unpack_volume()
        rv  = self.grid.res_vector
        vsv = self.grid.voxel_size_vector
        ugrid = UniformGrid()
        # Set the grid dimensions: shape + 1 because we want to inject our values on
        #   the CELL data
        ugrid.dimensions = rv + 1
        # Edit the spatial reference
        ugrid.spacing = vsv  # These are the cell sizes along each axis
        # .view(uint8) avoids int64 upcast (8 GB at 1024^3); stays in uint8
        ugrid.cell_data['vol'] = V.flatten(order="F").view(np.uint8) * volume_scale
        LOGGER.info(f"END render_uniform_grid")
        mem = MEMORY_USAGE(offset=mem0)
        LOGGER.info(f"DELTA MEMORY USED: {mem/2**30:0.2f} GB")
        LOGGER.info(40*"*")
        TIMING_END("render_uniform_grid")
        return ugrid

    def render_cdt_grid(self, mc_stride=1):
        """Return ImageData with float32 CDT distance field in real units (mm).

        The chamfer distance transform (chessboard metric) produces a signed
        distance field: positive inside, negative outside. Distances are
        scaled from voxel units to real metric units using voxel_size.

        Useful for multi-isovalue visualization::

            grid = model.render_cdt_grid(mc_stride=2)
            contours = grid.contour([0.0, 0.5, 1.0], scalars='cdt_distance')

        Args:
            mc_stride: Subsample factor for the distance field (default 1).

        Returns:
            pv.ImageData with point_data['cdt_distance'] (float32, mm).
        """
        if self.voxel_data is None:
            self.render_volume()
        from voxelcad._kernels import compute_cdt_field
        rx, ry, rz = self.grid.res_vector
        vsv = self.grid.voxel_size_vector
        cdt = compute_cdt_field(
            self.voxel_data, rx, ry, rz, stride=mc_stride,
            voxel_size=vsv)
        ugrid = UniformGrid()
        ugrid.dimensions = np.array(cdt.shape)
        ugrid.spacing = vsv * mc_stride
        ugrid.origin = self._sample_origin(mc_stride, pad=1)
        ugrid.point_data['cdt_distance'] = cdt.ravel(order='F')
        return ugrid

    def render_volume_mesh(self, cache=True):
        #REF https://stackoverflow.com/questions/6030098/how-to-display-a-3d-plot-of-a-3d-array-isosurface-in-matplotlib-mplot3d-or-simil/35472146
        TIMING_START("render_volume_mesh")
        t0 = time.time()
        LOGGER.info(40*"*")
        LOGGER.info(f"{self.__class__} -> super().render_volume_mesh")
        mem0 = MEMORY_USAGE()
        LOGGER.info(f"TOTAL MEMORY USED: {mem0/2**30:0.2f} GB")
        LOGGER.info(40*"-")
        if cache and self.pv_vol is not None:
            return self.pv_vol
        pv_grid = self.render_uniform_grid()
        pv_vol = pv_grid.threshold(0.5) #convert to unstructured grid of just the solid areas
        #DEBUG_TAG(currentframe());DEBUG_EMBED(local_ns=locals(),global_ns=globals())
        if cache:
            self.pv_vol = pv_vol
        t1 = time.time()
        LOGGER.info(f"END render_volume_mesh, time: {t1-t0:0.1f} s")
        mem = MEMORY_USAGE(offset=mem0)
        LOGGER.info(f"DELTA MEMORY USED: {mem/2**30:0.2f} GB")
        LOGGER.info(40*"*")
        TIMING_END("render_volume_mesh")
        return pv_vol

    def _world_origin(self):
        """World coordinates of the grid origin (xlim[0], ylim[0], zlim[0]).

        Mesh kernels work in grid-local coordinates; this offset puts
        their output in the same world frame as the model's grid.
        """
        return (float(self.grid.xlim[0]), float(self.grid.ylim[0]),
                float(self.grid.zlim[0]))

    def _sample_origin(self, stride, pad):
        """World coordinates of element [0, 0, 0] of a sampled field.

        A field sampled every `stride` voxels, with `pad` border samples in
        front, holds voxel (i - pad) * stride at index i. A voxel's value
        belongs to its center, half a voxel from its corner.
        """
        vsv = self.grid.voxel_size_vector.astype('float64')
        return np.array(self._world_origin()) + (0.5 - pad * stride) * vsv

    def render_surface_mesh(self, isovalue=0.0, lowpass_cutoff=0.25,
                                lowpass_order=4,
                                cache=True, only_largest_component=False,
                                target_reduction=0.0, mc_stride=1,
                                method='auto', filter_first=None):
        """Extract smooth surface mesh from binary voxel volume.

        Two methods available:
        - 'cdt': CDT signed distance field + Butterworth convolution.
            Required for non-zero isovalue (offset surfaces).
        - 'fast_smooth': Fused scale + convolve (no CDT, faster, lower memory).
            Only supports isovalue=0.0 (zero-crossing). If isovalue != 0.0,
            falls back to 'cdt' automatically.
        - 'auto': selects 'fast_smooth' (fused streaming pipeline), or 'cdt'
            for an offset surface

        Args:
            isovalue: How far to move the surface inward, in the units of the
                part; negative moves it outward. 0.0 = the part itself
                (default). Needs scipy, and takes method 'cdt'.
            lowpass_cutoff: Cutoff frequency as fraction of Nyquist
                (0.0-0.5 cycles/voxel).  Removes staircase artifacts
                above this frequency.  0 disables filtering.
            lowpass_order: Butterworth filter order (default 4).
                Higher = sharper cutoff, more ringing near thin features.
            cache: If True, keep the mesh in self.pv_surf and return it again
                when the same options are asked for. Other options make a
                new mesh, which takes its place. So does a new array in
                voxel_data; changing the array in place is not noticed, and
                returns the old mesh.
            only_largest_component: If True, keep only the piece that encloses
                the most volume, with its cavities.
            target_reduction: Fraction of triangles to remove (0.0-0.95).
                0.0 = no decimation (default), 0.9 = reduce to 10%.
                Uses quadric error metric decimation (single pass).
            mc_stride: Subsample factor for SDF computation. stride=2
                computes distance transform at half resolution (8x fewer
                voxels). A wall needs about mc_stride + 1 voxels to come out
                whole; a ThinWallWarning tells when part of the solid is
                missing from the mesh, a ClosedGapWarning when slots, holes or
                channels are closed in it.
            method: 'auto', 'cdt', or 'fast_smooth'.
            filter_first: With mc_stride above 1, smooth all voxels and then
                keep every mc_stride-th (the default). False smooths only
                those that are kept: thin walls and gaps can fall between
                them. Method 'cdt' has no such choice, except for an offset
                surface.

        Returns:
            PyVista PolyData surface mesh.
        """
        TIMING_START("render_surface_mesh")
        t0 = time.time()
        LOGGER.info(f"{self.__class__.__name__} -> render_surface_mesh")
        mem0 = MEMORY_USAGE()
        # Validate method
        if method not in ('auto', 'cdt', 'fast_smooth'):
            raise ValueError(
                f"Unknown method {method!r}. "
                f"Use 'auto', 'cdt', or 'fast_smooth'.")
        _check_options(isovalue, lowpass_cutoff, lowpass_order,
                       target_reduction, mc_stride)
        filter_first = _filters_first(filter_first, method, isovalue,
                                      mc_stride, lowpass_cutoff)
        if method == 'auto':
            method = 'fast_smooth' if isovalue == 0.0 else 'cdt'
        if method == 'fast_smooth' and isovalue != 0.0:
            import warnings
            warnings.warn(
                f"Scaled smoothing only supports isovalue=0.0 (got "
                f"{isovalue}). Falling back to CDT method.",
                stacklevel=2)
            method = 'cdt'
        # A mesh handed to the model, not made here, has no options to compare
        supplied = (self.pv_surf is not None
                    and self.pv_surf is not self._surf_cache.get('mesh'))
        # Ensure volume is rendered
        if self.voxel_data is None and not (cache and supplied):
            self.render_volume()
        # Everything that shapes the mesh. target_reduction does not: it is
        # applied to the cached mesh.
        options = (method, float(isovalue), float(lowpass_cutoff),
                   lowpass_order, mc_stride, bool(only_largest_component),
                   filter_first)
        if cache and self.pv_surf is not None and (
                supplied or (self._surf_cache['options'] == options
                             and self._surf_cache['voxels'] is self.voxel_data
                             and self._surf_cache['grid'] is self.grid)):
            # The mesh is no better the second time
            if not supplied and self._surf_cache['stats'] is not None:
                check_mesh(self._surf_cache['stats'], self.grid, mc_stride,
                           filter_first)
            if target_reduction > 0 and self.pv_surf.n_cells > 0:
                _t0 = time.time()
                n_before = self.pv_surf.n_cells
                LOGGER.info(f"\tdecimating cached mesh ({n_before} tris, "
                            f"target_reduction={target_reduction})...")
                result = _reduced(self.pv_surf, target_reduction)
                LOGGER.info(f"\t...decimated to {result.n_cells} tris "
                            f"in {time.time()-_t0:.2f} s")
                return result
            return self.pv_surf
        # --- Surface extraction (method-dependent) ---
        # fast_smooth with fused kernel produces pv_surf directly.
        # All other paths produce 'scalar_field' for marching cubes below.
        _fused_mesh_done = False
        # Of the sampled field: from the grid's own place, and its border.
        # Every other way below drops the border at stride 1, keeps it above.
        shift, border = np.zeros(3), 0 if mc_stride == 1 else 1
        # Loss check: an offset surface (isovalue != 0) is meant to differ
        stats = {} if isovalue == 0.0 else None
        if method == 'fast_smooth':
            # Try fully fused path (streaming, no intermediate SDF volume)
            from voxelcad._kernels import fused_mesh_export as _fused_me
            from voxelcad._kernels import fused_scale_convolve as _fused_sc
            if _fused_me is not None and not (filter_first
                                              and _fused_sc is None):
                _t0 = time.time()
                rx, ry, rz = self.grid.res_vector
                vsv = self.grid.voxel_size_vector
                from voxelcad.utils.spectral import compute_butterworth_kernel
                kern = compute_butterworth_kernel(
                    order=lowpass_order, cutoff=lowpass_cutoff, radius=3)
                LOGGER.info(f"\tFused mesh export on ({rx},{ry},{rz}) "
                            f"stride={mc_stride} cutoff={lowpass_cutoff}...")
                ox, oy, oz = self._world_origin()
                field, weights = None, kern['int8']
                if filter_first:
                    field = _fused_sc(self.voxel_data, rx, ry, rz,
                                      kern['int8_fine'], stride=mc_stride,
                                      filter_first=True)
                    weights = _AS_IT_IS
                verts, faces = _fused_me(
                    self.voxel_data, rx, ry, rz, weights,
                    vsv[0], vsv[1], vsv[2],
                    stride=mc_stride, isovalue=isovalue, sdf_input=field,
                    ox=ox, oy=oy, oz=oz, stats=stats)
                LOGGER.info(f"\t...fused mesh completed in "
                            f"{time.time()-_t0:.1f} s "
                            f"({faces.shape[0]} tris)")
                import pyvista as pv
                if faces.shape[0] > 0:
                    pv_faces = np.column_stack([
                        np.full(faces.shape[0], 3, dtype=np.int32),
                        faces,
                    ])
                    pv_surf = pv.PolyData(verts, pv_faces)
                else:
                    pv_surf = pv.PolyData()
                _fused_mesh_done = True
            else:
                # Fallback: 3-stage (scale+convolve -> MC below)
                _t0 = time.time()
                if _fused_sc is None:
                    from voxelcad._kernels import kernel_error
                    raise kernel_error(
                        "Scaled smoothing (method='auto' or 'fast_smooth')",
                        instead="Until then method='cdt' works without it, "
                                "more slowly.")
                rx, ry, rz = self.grid.res_vector
                from voxelcad.utils.spectral import compute_butterworth_kernel
                kern = compute_butterworth_kernel(
                    order=lowpass_order, cutoff=lowpass_cutoff, radius=3)
                LOGGER.info(f"\tFused scale+convolve on ({rx},{ry},{rz}) "
                            f"stride={mc_stride} cutoff={lowpass_cutoff}...")
                scalar_field = _fused_sc(
                    self.voxel_data, rx, ry, rz,
                    kern['int8_fine' if filter_first else 'int8'],
                    stride=mc_stride, filter_first=filter_first)
                # Strip padding for stride=1 (matches CDT path convention)
                if mc_stride == 1:
                    scalar_field = scalar_field[1:-1, 1:-1, 1:-1].copy()
                LOGGER.info(f"\t...fused kernel completed in "
                            f"{time.time()-_t0:.1f} s, "
                            f"shape={scalar_field.shape}, "
                            f"dtype={scalar_field.dtype}")
        elif isovalue != 0.0:
            # Offset surface: a field of true distances that is zero on it
            need_scipy()
            _t0 = time.time()
            from voxelcad._kernels import fused_scale_convolve as _fused_sc
            from voxelcad.utils.spectral import compute_butterworth_kernel
            kern = compute_butterworth_kernel(
                order=lowpass_order, cutoff=lowpass_cutoff,
                radius=3)['int8_fine' if filter_first else 'int8']
            V = self._unpack_volume()
            if _fused_sc is not None:
                rx, ry, rz = self.grid.res_vector
                own = _fused_sc(self.voxel_data, rx, ry, rz, kern,
                                stride=mc_stride, filter_first=filter_first)
            else:
                own = smooth_samples(V, kern, mc_stride, filter_first)
            # The surface of the part itself, as 'fast_smooth' makes it, with
            # the center of the first sample at 0
            spacing = self.grid.voxel_size_vector.astype('float64') * mc_stride
            own_surf = _marching_cubes(own, spacing, -spacing)
            own_stats = field_stats(V, own, mc_stride)
            del V
            own_faces = own_surf.faces.reshape(-1, 4)[:, 1:]
            own_stats['volume'] = (mesh_volume(own_surf.points, own_faces)
                                   if len(own_faces) else 0.0)
            check_mesh(own_stats, self.grid, mc_stride, filter_first)
            scalar_field, room = offset_field(
                own[1:-1, 1:-1, 1:-1] > 0, spacing, isovalue,
                own_surf.points, own_faces)
            shift, border = -room * spacing, 1
            # On the moved surface it is zero, and as smooth as the part
            isovalue, lowpass_cutoff = 0.0, 0
            LOGGER.info(f"\t...offset field {scalar_field.shape} in "
                        f"{time.time()-_t0:.1f} s")
        else:
            # CDT path: try fused kernel with SDF input, fall back to 3-stage
            _t0 = time.time()
            from voxelcad._kernels import compute_sdf_cdt as _cython_sdf_cdt
            from voxelcad._kernels import fused_mesh_export as _fused_me_cdt
            if (_cython_sdf_cdt is not None
                    and _fused_me_cdt is not None
                    and self.voxel_data is not None):
                rx, ry, rz = self.grid.res_vector
                vsv = self.grid.voxel_size_vector
                from voxelcad.utils.spectral import compute_butterworth_kernel
                kern = compute_butterworth_kernel(
                    order=lowpass_order, cutoff=lowpass_cutoff, radius=3)
                LOGGER.info(f"\tCDT + fused mesh on ({rx},{ry},{rz}) "
                            f"stride={mc_stride} iso={isovalue}...")
                _sdf_int8 = _cython_sdf_cdt(
                    self.voxel_data, rx, ry, rz, mc_stride)
                ox, oy, oz = self._world_origin()
                verts, faces = _fused_me_cdt(
                    self.voxel_data, rx, ry, rz, kern['int8'],
                    vsv[0], vsv[1], vsv[2],
                    stride=mc_stride, isovalue=isovalue,
                    sdf_input=_sdf_int8,
                    ox=ox, oy=oy, oz=oz, stats=stats)
                LOGGER.info(f"\t...CDT + fused mesh completed in "
                            f"{time.time()-_t0:.1f} s "
                            f"({faces.shape[0]} tris)")
                import pyvista as pv
                if faces.shape[0] > 0:
                    pv_faces = np.column_stack([
                        np.full(faces.shape[0], 3, dtype=np.int32),
                        faces,
                    ])
                    pv_surf = pv.PolyData(verts, pv_faces)
                else:
                    pv_surf = pv.PolyData()
                _fused_mesh_done = True
            elif _cython_sdf_cdt is not None and self.voxel_data is not None:
                # Fallback: CDT + separate Butterworth + sweep_mc_mesh
                rx, ry, rz = self.grid.res_vector
                LOGGER.info(f"\tCython CDT int8 SDF on ({rx},{ry},{rz}) "
                            f"stride={mc_stride}...")
                scalar_field = _cython_sdf_cdt(
                    self.voxel_data, rx, ry, rz, mc_stride)
                if mc_stride == 1:
                    scalar_field = scalar_field[1:-1, 1:-1, 1:-1].copy()
                LOGGER.info(f"\t...Cython CDT completed in "
                            f"{time.time()-_t0:.1f} s, "
                            f"shape={scalar_field.shape}, "
                            f"dtype={scalar_field.dtype}")
            else:
                try:
                    from scipy.ndimage import distance_transform_cdt
                except ImportError:
                    from voxelcad._kernels import kernel_error
                    raise kernel_error(
                        "render_surface_mesh() without scipy",
                        instead="Or install scipy: pip install scipy")
                # With a border of empty samples, also at stride 1: a solid that
                # reaches the end of the grid has its surface there
                V = np.pad(self._unpack_volume()[
                    ::mc_stride, ::mc_stride, ::mc_stride], 1)
                border = 1
                LOGGER.info(f"\tscipy CDT fallback on {V.shape} volume "
                            f"(stride={mc_stride})...")
                scalar_field = (
                    distance_transform_cdt(V, metric='chessboard')
                    .astype(np.float32)
                    - distance_transform_cdt(~V, metric='chessboard')
                    .astype(np.float32))
                del V
                LOGGER.info(f"\t...scipy CDT completed in "
                            f"{time.time()-_t0:.1f} s, "
                            f"shape={scalar_field.shape}, "
                            f"dtype={scalar_field.dtype}")
            # Butterworth low-pass filter (CDT fallback path only;
            # fused CDT path includes convolution in the kernel)
            if lowpass_cutoff > 0 and not _fused_mesh_done:
                _t0 = time.time()
                from voxelcad._kernels import (
                    convolve_sdf_spatial as _cython_conv)
                if _cython_conv is not None:
                    from voxelcad.utils.spectral import (
                        compute_butterworth_kernel)
                    LOGGER.info(f"\tCython int8 spatial convolution "
                                f"(cutoff={lowpass_cutoff})...")
                    kern = compute_butterworth_kernel(
                        order=lowpass_order, cutoff=lowpass_cutoff, radius=3)
                    scalar_field = _cython_conv(
                        np.ascontiguousarray(scalar_field), kern['int8'])
                    if mc_stride > 1:
                        # Saturated empty border, as in the fused kernels
                        for face in (np.s_[[0, -1]], np.s_[:, [0, -1]],
                                     np.s_[:, :, [0, -1]]):
                            scalar_field[face] = -128
                    LOGGER.info(f"\t...filtering completed in "
                                f"{time.time()-_t0:.1f} s")
                else:
                    LOGGER.info(f"\tFFT low-pass filter "
                                f"(cutoff={lowpass_cutoff})...")
                    from scipy.fft import rfftn, irfftn, fftfreq, rfftfreq
                    rx, ry, rz = scalar_field.shape
                    fx = fftfreq(rx).astype(np.float32)
                    fy = fftfreq(ry).astype(np.float32)
                    fz_sq = (rfftfreq(rz).astype(np.float32))**2
                    D_fft = rfftn(scalar_field.astype(np.float32))
                    del scalar_field
                    inv_cutoff_sq = np.float32(1.0 / lowpass_cutoff**2)
                    for i in range(rx):
                        fx_sq = fx[i]**2
                        fxy_sq = fx_sq + fy**2
                        freq_mag_sq = fxy_sq[:, None] + fz_sq[None, :]
                        H_slice = (1.0 / (
                            1.0 + (freq_mag_sq * inv_cutoff_sq)**lowpass_order
                        )).astype(np.float32)
                        D_fft[i, :, :] *= H_slice
                    del H_slice, fxy_sq, freq_mag_sq
                    scalar_field = irfftn(D_fft, s=(rx, ry, rz))
                    del D_fft
                    LOGGER.info(f"\t...filtering completed in "
                                f"{time.time()-_t0:.1f} s")
        # --- Marching cubes (when fused path didn't produce mesh) ---
        if not _fused_mesh_done:
            vsv = self.grid.voxel_size_vector * mc_stride
            ox, oy, oz = shift + self._sample_origin(mc_stride, pad=border)
            if stats is not None:
                stats.update(field_stats(
                    self._unpack_volume(), scalar_field, mc_stride))
            _t0 = time.time()
            pv_surf = _marching_cubes(
                scalar_field, vsv, (ox, oy, oz), isovalue)
            del scalar_field
            LOGGER.info(f"\t...MC completed in {time.time()-_t0:.1f} s "
                        f"({pv_surf.n_cells} tris)")
            if stats is not None:
                stats['volume'] = 0.0 if pv_surf.n_cells == 0 else mesh_volume(
                    pv_surf.points, pv_surf.faces.reshape(-1, 4)[:, 1:])
        if only_largest_component and pv_surf.n_points > 0:
            _t0 = time.time()
            LOGGER.info(f"\textracting largest component "
                        f"({pv_surf.n_cells} tris)...")
            before = pv_surf
            pv_surf = largest_piece(before)
            if stats is not None:
                stats.update(left_out_stats(
                    before, pv_surf, self.voxel_data, self._voxel_shape,
                    self.grid, mc_stride))
            del before
            LOGGER.info(f"\t...extracted ({pv_surf.n_cells} tris) "
                        f"in {time.time()-_t0:.2f} s")
        if stats is not None:
            check_mesh(stats, self.grid, mc_stride, filter_first)
        # Cache the full-resolution mesh before decimation
        if cache:
            self.pv_surf = pv_surf
            self._surf_cache = {'mesh': pv_surf, 'options': options,
                                'voxels': self.voxel_data, 'grid': self.grid,
                                'stats': stats}
        # Decimate after caching so cached mesh stays full-res
        if target_reduction > 0 and pv_surf.n_cells > 0:
            _t0 = time.time()
            n_before = pv_surf.n_cells
            LOGGER.info(f"\tdecimating mesh ({n_before} tris, "
                        f"target_reduction={target_reduction})...")
            pv_surf = _reduced(pv_surf, target_reduction)
            LOGGER.info(f"\t...decimated to {pv_surf.n_cells} tris "
                        f"in {time.time()-_t0:.2f} s")
        t1 = time.time()
        LOGGER.info(f"END render_surface_mesh, time: {t1-t0:.1f} s")
        mem = MEMORY_USAGE(offset=mem0)
        LOGGER.info(f"DELTA MEMORY USED: {mem/2**30:.2f} GB")
        TIMING_END("render_surface_mesh")
        return pv_surf

    def analyze_spectrum(self, lowpass_cutoff=0.25, plot=True,
                         save_path=None, n_bins=None):
        """Analyze the SDF's frequency content with optional plots.

        Computes the signed distance field, then analyzes its radial
        power spectrum to estimate bandwidth and safe stride values.

        Parameters
        ----------
        lowpass_cutoff : float
            Butterworth cutoff for comparison. Default 0.25.
        plot : bool
            If True, generate diagnostic PNG plots.
        save_path : str, optional
            Directory to save plots. Defaults to current directory.
        n_bins : int, optional
            Radial frequency bins.

        Returns
        -------
        dict
            Keys: ``freq_bins``, ``power``, ``bandwidth_99``,
            ``bandwidth_95``, ``recommended_cutoff``, ``safe_stride``,
            ``sdf_raw`` (the raw SDF array for further analysis).
        """
        from scipy.ndimage import distance_transform_edt as edt
        from .utils.spectral import (
            radial_power_spectrum, estimate_bandwidth,
            safe_stride, recommend_cutoff,
            plot_radial_spectrum, plot_filter_effect,
            plot_spectrum_slices, plot_cumulative_energy,
        )

        if self.voxel_data is None:
            self.render_volume()

        V = self._unpack_volume()
        LOGGER.info(f"analyze_spectrum: computing SDF on {V.shape} volume...")
        dist = edt(V) - edt(~V)
        del V
        dist = dist.astype(np.float32)

        freq_bins, power = radial_power_spectrum(dist, n_bins=n_bins)
        bw99 = estimate_bandwidth(freq_bins, power, 0.99)
        bw95 = estimate_bandwidth(freq_bins, power, 0.95)
        rec_cutoff = recommend_cutoff(freq_bins, power, method='energy')
        stride = safe_stride(bw99)

        LOGGER.info(f"  bandwidth_99 = {bw99:.4f} cyc/vox")
        LOGGER.info(f"  bandwidth_95 = {bw95:.4f} cyc/vox")
        LOGGER.info(f"  recommended_cutoff = {rec_cutoff:.4f}")
        LOGGER.info(f"  safe_stride = {stride}")

        result = dict(
            freq_bins=freq_bins, power=power,
            bandwidth_99=bw99, bandwidth_95=bw95,
            recommended_cutoff=rec_cutoff, safe_stride=stride,
            sdf_raw=dist,
        )

        if plot:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            import os

            save_dir = save_path or '.'
            name = self.__class__.__name__
            res = self.grid.res_vector[0]

            # 1. Radial power spectrum
            fig = plot_radial_spectrum(
                freq_bins, power, cutoff=lowpass_cutoff,
                bandwidth=bw99,
                title=f'{name} {res}^3 — Radial Power Spectrum')
            path = os.path.join(save_dir,
                                f'spectrum_{name}_{res}.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            LOGGER.info(f"  saved: {path}")

            # 2. Cumulative energy
            markers = {
                f'cutoff ({lowpass_cutoff})': lowpass_cutoff,
                f'bw99 ({bw99:.3f})': bw99,
            }
            fig = plot_cumulative_energy(
                freq_bins, power, markers=markers,
                title=f'{name} {res}^3 — Cumulative Energy')
            path = os.path.join(save_dir,
                                f'cumulative_{name}_{res}.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            LOGGER.info(f"  saved: {path}")

            # 3. 2D spectrum slices
            fig = plot_spectrum_slices(
                dist, title_prefix=f'{name} {res}^3')
            path = os.path.join(save_dir,
                                f'slices_{name}_{res}.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            LOGGER.info(f"  saved: {path}")

            # 4. Filter effect (before/after Butterworth)
            from scipy.fft import rfftn, irfftn, fftfreq, rfftfreq
            rx, ry, rz = dist.shape
            fx = fftfreq(rx)
            fy = fftfreq(ry)
            fz = rfftfreq(rz)
            FX, FY, FZ = np.meshgrid(fx, fy, fz, indexing='ij')
            freq_mag = np.sqrt(FX**2 + FY**2 + FZ**2)
            H = (1.0 / (1.0 + (freq_mag / lowpass_cutoff)**8)
                 ).astype(np.float32)
            del FX, FY, FZ, freq_mag
            D_fft = rfftn(dist)
            D_fft *= H
            del H
            dist_filt = irfftn(D_fft, s=(rx, ry, rz))
            del D_fft

            fig = plot_filter_effect(
                dist, dist_filt, cutoff=lowpass_cutoff,
                n_bins=n_bins,
                title=f'{name} {res}^3 — Filter Effect')
            path = os.path.join(save_dir,
                                f'filter_{name}_{res}.png')
            fig.savefig(path, dpi=150, bbox_inches='tight')
            plt.close(fig)
            LOGGER.info(f"  saved: {path}")
            del dist_filt

        return result

    def plot(self, *args, mode="volume", **kwargs):
        """Plot the model.

        Args:
            mode: "volume" for voxel volume mesh, "surf" for EDT surface mesh.
            target_reduction: (surf mode only) Fraction of triangles to remove.
            *args, **kwargs: Passed to PyVista plot().
        """
        t0 = time.time()
        LOGGER.info(f"{self.__class__.__name__} -> plot(mode={mode!r})")
        kwargs['color'] = kwargs.get('color', 'white')
        if mode == "surf":
            target_reduction = kwargs.pop('target_reduction', 0.0)
            mc_stride = kwargs.pop('mc_stride', 2)
            surf = self.render_surface_mesh(
                target_reduction=target_reduction, mc_stride=mc_stride)
            LOGGER.info(f"\tplotting surface ({surf.n_cells} tris)...")
            _t0 = time.time()
            surf.plot(*args, **kwargs)
            LOGGER.info(f"\t...plot completed in {time.time()-_t0:.1f} s")
        else:
            vol_mesh = self.render_volume_mesh()
            LOGGER.info(f"\tplotting volume mesh...")
            _t0 = time.time()
            vol_mesh.plot(*args, **kwargs)
            LOGGER.info(f"\t...plot completed in {time.time()-_t0:.1f} s")
        LOGGER.info(f"END plot, total time: {time.time()-t0:.1f} s")

    def export(self, filename, **kwargs):
        t0 = time.time()
        LOGGER.info(f"{self.__class__.__name__} -> export({filename!r})")
        basepath, ext = os.path.splitext(filename)
        if ext == ".stl":
            isovalue = kwargs.pop('isovalue', 0.0)
            lowpass_cutoff = kwargs.pop('lowpass_cutoff', 0.25)
            lowpass_order = kwargs.pop('lowpass_order', 4)
            only_largest = kwargs.pop('only_largest_component', False)
            cache = kwargs.pop('cache', True)
            target_reduction = kwargs.pop('target_reduction', 0.0)
            mc_stride = kwargs.pop('mc_stride', 2)
            compute_normals = kwargs.pop('compute_normals', True)
            method = kwargs.pop('method', 'auto')
            filter_first = kwargs.pop('filter_first', None)
            if kwargs:
                raise TypeError(f"export() has no option "
                                f"{', '.join(map(repr, sorted(kwargs)))}")
            if method not in ('auto', 'cdt', 'fast_smooth'):
                raise ValueError(f"Unknown method {method!r}. "
                                 f"Use 'auto', 'cdt', or 'fast_smooth'.")
            _check_options(isovalue, lowpass_cutoff, lowpass_order,
                           target_reduction, mc_stride)
            filter_first = _filters_first(filter_first, method, isovalue,
                                          mc_stride, lowpass_cutoff)
            # Lazy render guard — fused path needs packed voxel_data
            if self.voxel_data is None:
                self.render_volume()
            # Fully fused STL: packed bits -> STL file (no intermediates)
            from voxelcad._kernels import fused_stl_export as _fused_stl
            from voxelcad._kernels import compute_sdf_cdt as _cdt_stl
            from voxelcad._kernels import fused_scale_convolve as _smooth
            use_fused_packed = (
                _fused_stl is not None
                and method in ('auto', 'fast_smooth')
                and not (filter_first and _smooth is None)
            )
            use_fused_cdt = (
                _fused_stl is not None
                and _cdt_stl is not None
                and method == 'cdt'
            )
            # What needs the mesh itself goes through render_surface_mesh
            streams = (isovalue == 0.0 and target_reduction == 0.0
                       and not only_largest)
            if (use_fused_packed or use_fused_cdt) and streams:
                _t0 = time.time()
                from voxelcad.utils.spectral import compute_butterworth_kernel
                rx, ry, rz = self.grid.res_vector
                kern = compute_butterworth_kernel(
                    order=lowpass_order, cutoff=lowpass_cutoff, radius=3)
                vsv = self.grid.voxel_size_vector
                ox, oy, oz = self._world_origin()
                _sdf_arg, weights = None, kern['int8']
                if filter_first:
                    LOGGER.info(f"\tsmooth all voxels + fused STL export...")
                    _sdf_arg = _smooth(self.voxel_data, rx, ry, rz,
                                       kern['int8_fine'], stride=mc_stride,
                                       filter_first=True)
                    weights = _AS_IT_IS
                elif use_fused_cdt:
                    LOGGER.info(f"\tCDT + fused STL export...")
                    _sdf_arg = _cdt_stl(
                        self.voxel_data, rx, ry, rz, mc_stride)
                else:
                    LOGGER.info(f"\tfused STL export (no intermediate volumes)...")
                stats = {} if isovalue == 0.0 else None
                n_tris = _fused_stl(
                    self.voxel_data, rx, ry, rz, weights,
                    vsv[0], vsv[1], vsv[2], filename,
                    stride=mc_stride, isovalue=isovalue,
                    compute_normals=int(compute_normals),
                    sdf_input=_sdf_arg,
                    ox=ox, oy=oy, oz=oz, stats=stats)
                LOGGER.info(f"\t...fused STL completed: {n_tris} tris "
                            f"in {time.time()-_t0:.2f} s")
                if stats is not None:
                    check_mesh(stats, self.grid, mc_stride, filter_first)
                if n_tris == 0:
                    _warn_empty(filename, self)
            else:
                if _fused_stl is None:
                    LOGGER.warning(
                        "fused_stl_export unavailable, falling back to "
                        "render_surface_mesh + save")
                surf_mesh = self.render_surface_mesh(
                    isovalue=isovalue,
                    lowpass_cutoff=lowpass_cutoff,
                    lowpass_order=lowpass_order,
                    cache=cache,
                    only_largest_component=only_largest,
                    target_reduction=target_reduction,
                    mc_stride=mc_stride,
                    method=method,
                    filter_first=filter_first,
                )
                _t0 = time.time()
                LOGGER.info(f"\tsaving STL ({surf_mesh.n_cells} tris)...")
                save_stl(surf_mesh, filename)
                if surf_mesh.n_cells == 0:
                    _warn_empty(filename, self)
                LOGGER.info(f"\t...save completed in {time.time()-_t0:.2f} s")
        elif ext == ".3mf":
            # The format has no normals; the defaults are those of STL
            kwargs.pop('compute_normals', None)
            surf_mesh = self.render_surface_mesh(
                **{'mc_stride': 2, **kwargs})
            _t0 = time.time()
            LOGGER.info(f"\tsaving 3MF ({surf_mesh.n_cells} tris)...")
            save_3mf(surf_mesh, filename)
            if surf_mesh.n_cells == 0:
                _warn_empty(filename, self)
            LOGGER.info(f"\t...save completed in {time.time()-_t0:.2f} s")
        else:
            raise ValueError(f"The filetype of extension '{ext}' is not recognized!")
        LOGGER.info(f"END export, total time: {time.time()-t0:.1f} s")

    def test_points(self, X, Y, Z):
        """Test if points defined by arrays X, Y, Z are in the volume."""
        LOGGER.info(40*"*")
        LOGGER.info(f"{self.__class__} -> super().test_points")
        mem0 = MEMORY_USAGE()
        LOGGER.info(f"TOTAL MEMORY USED: {mem0/2**30:0.2f} GB")
        LOGGER.info(40*"-")
        I,J,K = self.index_transform(X,Y,Z)
        if self.voxel_data is None:
            self.render_volume()
        V = self._unpack_volume()
        in_volume = np.where((I >=0) & (J >=0) & (K >=0),V[I,J,K],False)
        #DEBUG_TAG(currentframe());DEBUG_EMBED(local_ns=locals(),global_ns=globals())
        LOGGER.info(f"END test_points")
        mem = MEMORY_USAGE(offset=mem0)
        LOGGER.info(f"DELTA MEMORY USED: {mem/2**30:0.2f} GB")
        LOGGER.info(40*"*")
        return in_volume

    def index_transform(self, X, Y, Z):
        LOGGER.info(40*"*")
        LOGGER.info(f"{self.__class__} -> super().index_transform")
        mem0 = MEMORY_USAGE()
        LOGGER.info(f"TOTAL MEMORY USED: {mem0/2**30:0.2f} GB")
        LOGGER.info(40*"-")
        LOGGER.debug(f"test_points: X.min()={X.min()},  X.max()={X.max()}")
        LOGGER.debug(f"test_points: Y.min()={Y.min()},  Y.max()={Y.max()}")
        LOGGER.debug(f"test_points: Z.min()={Z.min()},  Z.max()={Z.max()}")
        def transform_coord_to_index(C,rc,c0,c1):
            i_test = np.floor(rc*(C-c0)/(c1-c0)).astype('int')
            I = np.where((0 <= i_test) & (i_test < rc),i_test,-1)
            LOGGER.debug(f"test_points: I.min()={I.min()},  I.max()={I.max()}")
            return I
        x0,x1 = self.grid.xlim; y0,y1 = self.grid.ylim; z0,z1 = self.grid.zlim
        rx, ry, rz = self.grid.res_vector
        I = transform_coord_to_index(X,rx,x0,x1)
        J = transform_coord_to_index(Y,ry,y0,y1)
        K = transform_coord_to_index(Z,rz,z0,z1)
        LOGGER.info(f"END index_transform")
        mem = MEMORY_USAGE(offset=mem0)
        LOGGER.info(f"DELTA MEMORY USED: {mem/2**30:0.2f} GB")
        LOGGER.info(40*"*")
        return I,J,K

    def translate(self, v):
        v = np.asarray(v, dtype='float64')
        M4 = np.eye(4)
        M4[:3, 3] = v
        M4inv = np.eye(4)
        M4inv[:3, 3] = -v
        new_grid = VoxelGrid(xlim=self.grid.xlim + v[0],
                             ylim=self.grid.ylim + v[1],
                             zlim=self.grid.zlim + v[2],
                             voxel_size=self.grid.voxel_size)
        return TransformedModel(self, M4, M4inv, new_grid)

    def rotate_x(self, degrees, **kwargs):
        return self.rotate([1.0,0,0], degrees, **kwargs)

    def rotate_y(self, degrees, **kwargs):
        return self.rotate([0,1.0,0], degrees, **kwargs)

    def rotate_z(self, degrees, **kwargs):
        return self.rotate([0,0,1.0], degrees, **kwargs)

    def rotate(self, v, degrees, return_matrices=False):
        #REF: https://en.wikipedia.org/wiki/Rotation_matrix
        #    "Rotation matrix from axis and angle"
        v = np.array(v)
        u = v/np.linalg.norm(v)
        ux,uy,uz = u
        theta = np.radians(degrees)
        c, s = np.cos(theta), np.sin(theta)
        omc = 1 - c
        Uxx = ux*ux*omc
        Uyy = uy*uy*omc
        Uzz = uz*uz*omc
        Uxy = ux*uy*omc
        Uxz = ux*uz*omc
        Uyz = uy*uz*omc
        R    = np.array(((c  + Uxx, Uxy-uz*s, Uxz+uy*s),
                         (Uxy+uz*s, c  + Uyy, Uyz-ux*s),
                         (Uxz-uy*s, Uyz+ux*s, c  + Uzz)))
        Rinv = np.array(((c  + Uxx, Uxy+uz*s, Uxz-uy*s),
                         (Uxy-uz*s, c  + Uyy, Uyz+ux*s),
                         (Uxz+uy*s, Uyz-ux*s, c  + Uzz)))
        if return_matrices:
            return (R,Rinv)
        else:
            m = self.apply_transformation(R,Rinv)
            LOGGER.debug(f"rotate: type={type(m).__name__}, grid={m.grid!r}")
            return m

    def scale(self, v):
        v = v*np.ones(3,dtype="float32")
        S    = np.array(((v[0],0,0),(0,v[1],0),(0,0,v[2])))
        Sinv = np.array(((1.0/v[0],0,0),(0,1.0/v[1],0),(0,0,1.0/v[2])))
        m = self.apply_transformation(S,Sinv)
        LOGGER.debug(f"scale: type={type(m).__name__}, grid={m.grid!r}")
        return m

    def apply_transformation(self, M, Minv):
        """Return a lazy TransformedModel (deferred materialization).

        Args:
            M: 3x3 forward transform matrix
            Minv: 3x3 inverse transform matrix
        """
        # Embed 3x3 into 4x4 homogeneous
        M4 = np.eye(4)
        M4[:3, :3] = M
        M4inv = np.eye(4)
        M4inv[:3, :3] = Minv
        C = self.grid.compute_box_corner_vectors()
        Ct = np.dot(C, M.T)
        xlim = (Ct[:,0].min(), Ct[:,0].max())
        ylim = (Ct[:,1].min(), Ct[:,1].max())
        zlim = (Ct[:,2].min(), Ct[:,2].max())
        new_grid = VoxelGrid(xlim, ylim, zlim,
                             voxel_size=self.grid.voxel_size)
        return TransformedModel(self, M4, M4inv, new_grid)

    def _ensure_rendered(self):
        """Ensure voxel_data is populated (render if needed)."""
        if self.voxel_data is None:
            self.render_volume()

    def _same_grid_op(self, other, np_op):
        """Tier 1: byte-level boolean op for same-grid operands."""
        self._ensure_rendered()
        other._ensure_rendered()
        packed = np_op(self.voxel_data, other.voxel_data)
        return VoxelModel(grid=self.grid, voxel_data=packed,
                          _voxel_shape=self._voxel_shape)

    def __or__(self, other):
        if (self.voxel_data is not None and other.voxel_data is not None
                and self.grid.same_grid(other.grid)):
            return self._same_grid_op(other, np.bitwise_or)
        return CSGModel(self, 'or', other, self.grid | other.grid)

    def __and__(self, other):
        if (self.voxel_data is not None and other.voxel_data is not None
                and self.grid.same_grid(other.grid)):
            return self._same_grid_op(other, np.bitwise_and)
        grid = self.grid & other.grid
        if not self.grid.overlaps(other.grid):
            # Nothing in common, and the box around both could be huge
            shape = tuple(int(r) for r in grid.res_vector)
            return VoxelModel(grid=grid, voxel_data=np.zeros(shape, bool))
        return CSGModel(self, 'and', other, grid)

    def __xor__(self, other):
        if (self.voxel_data is not None and other.voxel_data is not None
                and self.grid.same_grid(other.grid)):
            return self._same_grid_op(other, np.bitwise_xor)
        return CSGModel(self, 'xor', other, self.grid | other.grid)

    def __sub__(self, other):
        _sub_op = lambda a, b: np.bitwise_and(a, np.bitwise_not(b))
        if (self.voxel_data is not None and other.voxel_data is not None
                and self.grid.same_grid(other.grid)):
            packed = _sub_op(self.voxel_data, other.voxel_data)
            return VoxelModel(grid=self.grid, voxel_data=packed,
                              _voxel_shape=self._voxel_shape)
        return CSGModel(self, 'sub', other, self.grid)

    def __invert__(self):
        self._ensure_rendered()
        packed = np.bitwise_not(self.voxel_data)
        return VoxelModel(grid=self.grid, voxel_data=packed,
                          _voxel_shape=self._voxel_shape)


class CSGModel(VoxelModel):
    """Lazy boolean combination — defers materialization until consumption.

    At render time, all leaves render on a common grid via render_on_grid(),
    then results are combined with byte-level bitwise ops.
    """

    _BYTEWISE_OP_MAP = {
        'or':  np.bitwise_or,
        'and': np.bitwise_and,
        'xor': np.bitwise_xor,
        'sub': lambda a, b: np.bitwise_and(a, np.bitwise_not(b)),
    }

    def __init__(self, left, op, right, grid):
        super().__init__(grid=grid)
        self.left = left
        self.op = op
        self.right = right

    def _collect_leaves(self, leaves, ops):
        """Recursively collect leaf models and operations (postfix order).

        Returns a reference token used as an operand by the parent op:
          - ref >= 0 → leaf index (also the position in the runtime stack,
            which starts with all N rendered leaves at indices 0..N-1).
          - ref <  0 → op result; the k-th op (0-indexed) produces
            stack[N + k] and is encoded here as -(k + 1).

        Storing the result as a leaf-count-and-ops-count sum at emit time
        (the prior approach) was incorrect: subsequent sibling subtrees
        continue to append leaves, so any operand that resolved via that
        sum landed on a stale leaf rather than the intended op result.
        See upstream issue #3.
        """
        if isinstance(self.left, CSGModel):
            left_ref = self.left._collect_leaves(leaves, ops)
        else:
            left_ref = len(leaves)
            leaves.append(LeafNode(self.left, self.left.grid))

        if isinstance(self.right, CSGModel):
            right_ref = self.right._collect_leaves(leaves, ops)
        else:
            right_ref = len(leaves)
            leaves.append(LeafNode(self.right, self.right.grid))

        op_idx = len(ops)
        ops.append((self.op, left_ref, right_ref))
        return -(op_idx + 1)

    def _plan_execution(self):
        """Build execution plan: collect leaves, compute common grid."""
        plan = ExecutionPlan()
        self._collect_leaves(plan.leaves, plan.operations)
        if not plan.leaves:
            return plan
        # Common grid = union of all leaf grids
        union_grid = plan.leaves[0].grid
        for leaf in plan.leaves[1:]:
            union_grid = union_grid | leaf.grid
        plan.common_grid = union_grid
        return plan

    def render_volume(self):
        """Render CSG tree: all leaves on common grid, byte-level combination."""
        if self.voxel_data is not None:
            return self.voxel_data

        plan = self._plan_execution()
        common_grid = plan.common_grid or self.grid

        TIMING_START("render_volume_csg")

        # Render all leaves onto common grid
        rendered = []
        for leaf in plan.leaves:
            if isinstance(leaf.model, TransformedModel):
                packed = leaf.model.source.render_on_grid(common_grid, leaf.model.M4inv)
            else:
                packed = leaf.model.render_on_grid(common_grid)
            rendered.append(packed)

        # Postfix combination with byte-level ops.
        # Operand refs: >=0 → leaf index; <0 → op result, position = N + (-ref - 1).
        n_leaves = len(rendered)
        stack = list(rendered)

        def _resolve(ref):
            return ref if ref >= 0 else n_leaves + (-ref - 1)

        for op, left_ref, right_ref in plan.operations:
            result = self._BYTEWISE_OP_MAP[op](
                stack[_resolve(left_ref)], stack[_resolve(right_ref)]
            )
            stack.append(result)

        self.voxel_data = stack[-1]
        self._voxel_shape = tuple(int(r) for r in common_grid.res_vector)
        self.grid = common_grid
        TIMING_END("render_volume_csg")
        return self.voxel_data


class TransformedModel(VoxelModel):
    """Lazy affine transform — thin wrapper passing M4inv to source.

    Uses 4x4 homogeneous matrices for full affine transforms.
    Chained transforms compose into a single matrix pair.
    """

    def __init__(self, source, M4, M4inv, grid):
        super().__init__(grid=grid)
        self.source = source
        self.M4 = M4
        self.M4inv = M4inv

    def render_volume(self):
        """Delegate to source with inverse transform."""
        if self.voxel_data is not None:
            return self.voxel_data
        self.voxel_data = self.source.render_on_grid(self.grid, self.M4inv)
        self._voxel_shape = tuple(int(r) for r in self.grid.res_vector)
        return self.voxel_data

    def _transform_corners(self, source, M4):
        """Compute new bounding grid from transformed source corners."""
        C = source.grid.compute_box_corner_vectors()
        Ch = np.hstack([C, np.ones((C.shape[0], 1))])
        Ct = (M4 @ Ch.T).T[:, :3]
        xlim = (Ct[:,0].min(), Ct[:,0].max())
        ylim = (Ct[:,1].min(), Ct[:,1].max())
        zlim = (Ct[:,2].min(), Ct[:,2].max())
        return VoxelGrid(xlim, ylim, zlim,
                         voxel_size=source.grid.voxel_size)

    def apply_transformation(self, M, Minv):
        """Compose: convert 3x3 to 4x4, then compose with existing."""
        M4_new = np.eye(4)
        M4_new[:3, :3] = M
        M4inv_new = np.eye(4)
        M4inv_new[:3, :3] = Minv
        composed_M4 = M4_new @ self.M4
        composed_M4inv = self.M4inv @ M4inv_new
        new_grid = self._transform_corners(self.source, composed_M4)
        return TransformedModel(self.source, composed_M4, composed_M4inv, new_grid)

    def translate(self, v):
        """Compose translation into the transform chain."""
        T = np.eye(4)
        T[:3, 3] = v
        Tinv = np.eye(4)
        Tinv[:3, 3] = -np.array(v)
        composed_M4 = T @ self.M4
        composed_M4inv = self.M4inv @ Tinv
        new_grid = self._transform_corners(self.source, composed_M4)
        return TransformedModel(self.source, composed_M4, composed_M4inv, new_grid)


def union_all(models):
    u = models[0]
    for m in models[1:]:
        u |= m
    return u
