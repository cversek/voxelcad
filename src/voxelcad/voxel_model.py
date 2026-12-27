import inspect, os, time
from dataclasses import dataclass, field
from typing import OrderedDict, List, Dict, Any, Optional, Tuple
import numpy as np
import pyvista as pv

import voxelcad.environment as ENV

from voxelcad.debug import create_logger, currentframe, DEBUG_TAG, DEBUG_EMBED, MEMORY_USAGE, TIMING_START, TIMING_END
LOGGER = create_logger(__name__)

from voxelcad import _kernels, inputs
from voxelcad.mesh_check import (ExportReport, check_mesh, field_stats,
                                 filled_volume, left_out_stats,
                                 mesh_volume, voxel_size_text)
from voxelcad.mesh_fill import fill
from voxelcad.mesh_repair import decimate, largest_piece, save_stl
from voxelcad.mesh_3mf import read_3mf, save_3mf
from voxelcad.whole_file import whole_file
from voxelcad.exact_mesh import onto_shape
from voxelcad.shape_tree import has_exact, shape_of
from voxelcad.memory import free_memory
from voxelcad.offset import need_scipy, offset_field, smooth_samples
from voxelcad.voxel_grid import VoxelGrid, UniformGrid, box_after


@dataclass
class LeafNode:
    """A leaf in the CSG tree with its grid info."""
    model: Any  # VoxelModel subclass
    grid: 'VoxelGrid'


@dataclass
class ExecutionPlan:
    """Query plan for CSG tree execution.

    All leaves render on a common grid via render_on_grid(),
    and are combined with byte-level bitwise ops.

    An operation is (name, left, right).  An operand from 0 on is a leaf; -1 is
    the result of the first operation, -2 that of the second, and so on.  Each
    result is used once.
    """
    leaves: List[LeafNode] = field(default_factory=list)
    operations: List[Tuple[str, int, int]] = field(default_factory=list)
    common_grid: Optional['VoxelGrid'] = None

    def volumes_at_once(self):
        """Packed volumes in memory at the worst moment of rendering."""
        kept, most = 0, 1
        for _, left, right in self.operations:
            kept -= (left < 0) + (right < 0)
            most = max(most, kept + 3)      # two operands and their result
            kept += 1
        return most

    def __repr__(self):
        return (f"ExecutionPlan(leaves={len(self.leaves)}, "
                f"common_grid={'set' if self.common_grid else 'None'})")


#: Voxels of a boolean, or of scaled data, may differ by this factor or less
MIXED_SIZES = 2.0
STRETCHED_DATA = 1.5

#: Lowest and highest corner of a box that holds nothing
_EMPTY_BOX = np.array([[np.inf]*3, [-np.inf]*3])


def _box_of(op, a, b):
    """A box outside which `a op b` cannot fill a voxel, from those of a, b."""
    if op == 'sub':
        return a
    if op == 'and':
        low, high = np.maximum(a[0], b[0]), np.minimum(a[1], b[1])
        return np.array((low, high)) if np.all(low <= high) else _EMPTY_BOX
    return np.array((np.minimum(a[0], b[0]), np.maximum(a[1], b[1])))


def _without(a, b):
    """Bytes of a without those of b, with no third array."""
    result = np.bitwise_not(b)
    return np.bitwise_and(a, result, out=result)


def _bytes_needed(grid, volumes=1):
    """What rendering takes, with so many volumes of packed voxels at once."""
    count = np.prod(grid.res_vector.astype(float))
    # Eight voxels are a byte; the NumPy path makes them as one byte each. It
    # is taken whenever there is no kernel, whatever use_cython says.
    kernel = ENV.use_cython and _kernels.CYTHON_AVAILABLE
    return count*volumes/8 + (0 if kernel else count)


def _where_the_size_is_from(grid):
    """A hint for those who did not know that there is a voxel_size."""
    if not np.allclose(grid.voxel_size, ENV.voxel_size):
        return ""
    # A hundredth of the longest side, in one digit
    start = float(f"{grid.compute_size_vector().max()/100:.0e}")
    return (f" {voxel_size_text(grid.voxel_size)} is what a part takes that is "
            f"made without one, voxelcad.ENV.voxel_size. A hundredth of the "
            f"longest side, {start:g}, is enough to begin with.")


def _check_fits(grid, volumes=1, inside=0, surface=0):
    """Refuse, before anything is allocated, voxels that memory can't hold.

    inside and surface are bytes to take besides.  With voxels f times as large
    the first shrink by f^3 and the second by f^2.
    """
    res = [int(n) for n in grid.res_vector]
    count = res[0]*res[1]*res[2]
    inside = inside + (_bytes_needed(grid, volumes) if volumes else 0)
    need = inside + surface
    free = free_memory()
    # Half of it: others use the machine too, and the sizes are estimates
    if need <= free/2:
        return
    larger = 1.0
    while inside/larger**3 + surface/larger**2 > free/2:
        larger *= 1.01
    # A little more than needed, for the room around the part
    larger = 1.05*larger*grid.voxel_size.astype(float)
    step = 10.0**(np.floor(np.log10(larger)) - 1)
    raise MemoryError(
        f"This part takes {' x '.join(map(str, res))} = {count:,} voxels, "
        f"and with them {need/1e9:.4g} GB of memory. That is more than half "
        f"of the {free/1e9:.4g} GB that are free. Use a larger voxel_size for "
        f"all that it is made of: {voxel_size_text(np.ceil(larger/step)*step)} "
        f"would fit, now it is {voxel_size_text(grid.voxel_size)}."
        + _where_the_size_is_from(grid))


def _warn_if_mixed(a, b):
    """Tell when a boolean brings together coarse voxels and fine ones.

    The finest size of a tree holds for all of it, so one forgotten voxel_size
    can cost a thousand times the memory.
    """
    def ratio(fine, coarse):
        return float((coarse/fine).max())

    fine = np.minimum(a.grid.voxel_size, b.grid.voxel_size)
    coarse = np.maximum(a._coarsest(), b._coarsest())
    here = ratio(fine, coarse)
    # Said already where the operands themselves were put together
    before = max(ratio(m.grid.voxel_size, m._coarsest()) for m in (a, b))
    if here <= (1 + 1e-6)*max(MIXED_SIZES, before):
        return
    size = voxel_size_text(fine)
    default = np.allclose(fine, ENV.voxel_size)
    inputs.warn(
        f"This combines parts with voxel_size={voxel_size_text(coarse)} and "
        f"voxel_size={size}. The finer one, {size}, is used for all of it: "
        f"{float((coarse/fine).prod()):,.0f} times as many voxels as with the "
        f"other. Give both the same voxel_size."
        + (f" {size} is what a part takes that is made without one, "
           f"voxelcad.ENV.voxel_size." if default else ""))


def _fills_a_voxel(model, voxels):
    """Whether a leaf fills any of the voxels; its middle is tried first."""
    low, high = model._own_box()
    middle = (low + high)/2
    reach = np.minimum((high - low)/2, 64*voxels.voxel_size.astype(float))
    near = voxels.around(middle - reach, middle + reach, room=1)
    if model.render_on_grid(near).any():
        return True
    whole = voxels.around(low, high, room=1)
    try:
        _check_fits(whole)
    except MemoryError:
        return True                     # nobody knows; don't blame it
    return bool(model.render_on_grid(whole).any())


def _too_thin(model, voxels):
    """The leaf without a filled voxel that left the model empty, or None."""
    if not model._is_tree:
        return None if _fills_a_voxel(model, voxels) else model
    left = _too_thin(model.left, voxels)
    if model.op == 'sub' or (model.op == 'and' and left is not None):
        return left
    right = _too_thin(model.right, voxels)
    return right if model.op == 'and' or left is not None else None


def _warn_empty(filename, model):
    text = f"The part is empty: {filename} holds no triangles"
    if model.voxel_data is not None and not model._unpack_volume().any():
        leaf, whose = model, "its voxels"
        if model._is_tree:
            leaf = _too_thin(model, model._tree_grid())
            shape = leaf.source if isinstance(leaf, TransformedModel) else leaf
            whose = f"the voxels of the {type(shape).__name__} in it"
        if leaf is None:
            text += (". The parts it is made of have filled voxels, but the "
                     "operations left none of them: a cut took everything "
                     "away, or parts to intersect don't meet")
        else:
            size = model.grid.voxel_size
            text += (f". None of {whose} is filled: either there is nothing, "
                     f"or it is all too thin to reach the middle of a voxel "
                     f"(voxel_size={voxel_size_text(size)}). A wall or rod "
                     f"needs voxels of half its thickness or less; try "
                     f"voxel_size={voxel_size_text(size, 4)}")
    inputs.warn(text)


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
    elif voxel_data.ndim > 1 or voxel_data.dtype != np.uint8:
        raise TypeError(f"voxel_data must be a boolean array, not "
                        f"{voxel_data.dtype}: give data.astype(bool), or "
                        f"data > level")
    if grid is None:
        return
    want = tuple(int(n) for n in grid.res_vector)
    n_bytes = (want[0] * want[1] * want[2] + 7) // 8
    if voxel_data.dtype != np.bool_ and len(voxel_data) != n_bytes:
        raise ValueError(
            f"A grid of {want} voxels packed into bits takes {n_bytes} bytes, "
            f"not {len(voxel_data)}. Give a boolean array of that shape, and "
            f"it is packed for you.")
    if shape is not None and tuple(shape) != want:
        raise ValueError(
            f"voxel_data of shape {tuple(shape)} does not fit a grid of {want} "
            f"voxels. Take both from the same part, part.grid and "
            f"part._unpack_volume().")


def _check_stride(mc_stride):
    if not mc_stride >= 1 or mc_stride != int(mc_stride):
        raise ValueError(f"mc_stride is a whole number from 1 on, got "
                         f"{mc_stride}")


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
    _check_stride(mc_stride)


def _show(mesh, args, kwargs):
    """mesh.plot(), with an error for unknown options that names our plot()."""
    try:
        mesh.plot(*args, **kwargs)
    except TypeError as exc:
        # PyVista has no list of its options, but it says which it doesn't know
        unknown = [name for name in kwargs if f'"{name}"' in str(exc)]
        if not unknown:
            raise
        raise TypeError(
            f"plot() has no option {', '.join(map(repr, unknown))}. It takes "
            f"those of PyVista's plot(), and with mode=\"surf\" those of "
            f"render_surface_mesh()") from None


def _reduced(mesh, target_reduction):
    """decimate(), and a warning when that cost the shape or fell short."""
    small = decimate(mesh, target_reduction)
    wanted = max(4, round(mesh.n_cells * (1 - target_reduction)))
    change = small.volume / mesh.volume - 1 if mesh.volume else 0.0
    said = []
    if small.n_cells > 1.01 * wanted + 2:
        said.append(f"{small.n_cells} triangles are left, not {wanted}: every "
                    f"piece, cavity and hole keeps a few, and so do places "
                    f"where triangles would cross")
    if abs(change) > 0.05:
        said.append(f"the volume went from {mesh.volume:.4g} to "
                    f"{small.volume:.4g}")
    if said:
        inputs.warn(f"target_reduction={target_reduction:g} is too much for "
                    f"this part: {', and '.join(said)}. Use a smaller one.")
    return small


class VoxelModel:
    # What the mesh in pv_surf was made with, see render_surface_mesh()
    _surf_cache = {}
    # What the mesh in pv_vol was made of, see render_volume_mesh()
    _vol_cache = {}
    # Box of the part itself, see _own_box()
    _box = None
    # Whether it is made of others, see CSGModel
    _is_tree = False
    # The voxels render_volume() made; others were put in by hand
    _rendered = None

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
        is_3mf = False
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
            pad = inputs.voxel_size(size)
            low = np.asarray(mesh.points, dtype=float).min(axis=0) - pad
            high = np.asarray(mesh.points, dtype=float).max(axis=0) + pad
            inputs.second_is_voxel_size(
                size, high - low - 2*pad, None if is_3mf else
                "The numbers in an STL, PLY or OBJ file have no unit and are "
                "taken as mm")
            grid = VoxelGrid(*zip(low, high), voxel_size=size)
            inner = 1
        elif voxel_size is not None:
            raise TypeError("A grid has its own voxel size: give one or the "
                            "other")
        else:
            inner = 0
        _check_fits(grid)
        part = cls(grid=grid, voxel_data=fill(mesh, grid),
                   _voxel_shape=tuple(int(n) for n in grid.res_vector))
        edge = inner*grid.compute_size_vector()/grid.res_vector
        part._box = grid.box() + (edge, -edge)
        part._rendered = part.voxel_data
        return part

    def _set_box(self, low, high, voxel_size):
        """Give a shape its box, and a grid around it.

        The grid has a voxel more on each side, so that the zero-crossing of
        the distance field never touches its border.
        """
        size = inputs.voxel_size(
            ENV.voxel_size if voxel_size is None else voxel_size)
        self._box = np.array((low, high), dtype=float)
        self.grid = VoxelGrid(*zip(self._box[0] - size, self._box[1] + size),
                              voxel_size=size)

    @property
    def _by_hand(self):
        """Whether voxel_data was put in from outside: then it is the part,
        and no longer the shape."""
        return (self.voxel_data is not None
                and self.voxel_data is not self._rendered)

    def _own_box(self):
        """Lowest and highest corner of the part, without the room around it.

        No voxel outside is filled.  Of an array that is the whole grid.
        """
        return (self.grid.box() if self._box is None or self._by_hand
                else self._box)

    def _tree_grid(self):
        """The grid that a boolean with this part has to take in."""
        return self.grid

    def _coarsest(self):
        """The largest voxel_size of the parts this one is made of."""
        return self.grid.voxel_size

    def _data_stretch(self):
        """How many times larger voxels that are data became, 0 without any.

        A shape can be evaluated at any voxel; an array only be looked up.
        """
        shape = (type(self)._render_cython is not VoxelModel._render_cython
                 or type(self)._render_numpy is not VoxelModel._render_numpy)
        return 0.0 if shape and not self._by_hand else 1.0

    def _formula(self):
        """The shape as functions, see shape_tree, or None if it has none."""
        return None

    def _check_mesh_fits(self, mc_stride, method, filter_first, isovalue,
                         kept=True, exact=False):
        """_check_fits() for the voxels, if they are still to be rendered, and
        for the surface.  kept: as a mesh, not written as it comes.

        The bytes are measured, on boxes and balls.
        """
        res = self.grid.res_vector.astype(float)
        count = res.prod()
        # An outward offset takes room on every side
        res += 2*max(0.0, -isovalue)/self.grid.voxel_size_vector
        samples = res.prod()/mc_stride**3
        if isovalue != 0.0:
            inside = 5*count + 55*samples
        elif method == 'cdt':
            inside = (3 if _kernels.CYTHON_AVAILABLE else 20)*samples
        else:
            inside = samples if filter_first else 0
        # A surface takes about as many cells as the sides of its box
        sides = (res[0]*res[1] + res[1]*res[2] + res[2]*res[0])/mc_stride**2
        _check_fits(self.grid, volumes=self.voxel_data is None, inside=inside,
                    surface=(3500 if exact else 1100 if kept else 45)*sides)

    def _check_exact(self, isovalue):
        """Refuse exact=True where it can't be kept."""
        if isovalue != 0.0:
            raise ValueError("exact=True gives the surface of the part itself, "
                             "and isovalue moves it off that: use one of them")
        if not has_exact(shape_of(self)):
            raise ValueError(
                "exact=True needs a part made of shapes, such as Cube or "
                "Cylinder, and this one is only voxels: an array, an imported "
                "mesh, or voxel_data set by hand. Leave exact out")

    def _surf_supplied(self):
        """Whether pv_surf was handed to the model, and not made here: it has
        no options to compare."""
        return (self.pv_surf is not None
                and self.pv_surf is not self._surf_cache.get('mesh'))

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
        if self._by_hand:
            # Not what the shape would fill, but the voxels that are there
            if ENV.use_cython and _kernels.resample_and_pack is not None:
                return VoxelModel._render_cython(self, grid, M4inv)
            return VoxelModel._render_numpy(self, grid, M4inv)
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
        # Two centers give the step, also where there is one layer only
        src_xcc, src_ycc, src_zcc = (
            np.append(at, at + step).astype(at.dtype) if len(at) == 1 else at
            for at, step in zip(self.grid.compute_cell_center_ranges(),
                                self.grid.voxel_size_vector))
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
        src_dx, src_dy, src_dz = (
            float(at[1] - at[0]) if len(at) > 1 else float(step)
            for at, step in zip((src_xcc, src_ycc, src_zcc),
                                self.grid.voxel_size_vector))

        dst_rx, dst_ry, dst_rz = [int(r) for r in grid.res_vector]
        V = np.zeros((dst_rx, dst_ry, dst_rz), dtype='bool', order='F')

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
            # matches Cython resample_and_pack: floor((x-x0)/dx + 0.5))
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
        _check_fits(self.grid)
        TIMING_START("render_volume")
        LOGGER.info(f"{self.__class__.__name__} -> render_volume")
        self.voxel_data = self._rendered = self.render_on_grid(self.grid)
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
        ugrid.origin = self._world_origin()
        # .view(uint8) avoids int64 upcast (8 GB at 1024^3); stays in uint8
        ugrid.cell_data['vol'] = V.flatten(order="F").view(np.uint8) * volume_scale
        LOGGER.info(f"END render_uniform_grid")
        mem = MEMORY_USAGE(offset=mem0)
        LOGGER.info(f"DELTA MEMORY USED: {mem/2**30:0.2f} GB")
        LOGGER.info(40*"*")
        TIMING_END("render_uniform_grid")
        return ugrid

    def render_cdt_grid(self, mc_stride=1):
        """The distance from the surface at each sample, in mm, as ImageData.

        Positive inside, negative outside, to about half a sample. For a
        smooth surface at a distance use isovalue of render_surface_mesh().

        Useful for multi-isovalue visualization::

            grid = model.render_cdt_grid(mc_stride=2)
            contours = grid.contour([0.0, 0.5, 1.0], scalars='cdt_distance')

        Args:
            mc_stride: Subsample factor for the distance field (default 1).

        Returns:
            pv.ImageData with point_data['cdt_distance'] (float32, mm).
        """
        _check_stride(mc_stride)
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
        made = self._vol_cache
        # A mesh that was handed to the model has no voxels to compare
        if cache and self.pv_vol is not None and (
                self.pv_vol is not made.get('mesh')
                or (made['voxels'] is self.voxel_data
                    and made['grid'] is self.grid)):
            return self.pv_vol
        pv_grid = self.render_uniform_grid()
        pv_vol = pv_grid.threshold(0.5) #convert to unstructured grid of just the solid areas
        #DEBUG_TAG(currentframe());DEBUG_EMBED(local_ns=locals(),global_ns=globals())
        if cache:
            self.pv_vol = pv_vol
            self._vol_cache = {'mesh': pv_vol, 'voxels': self.voxel_data,
                               'grid': self.grid}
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
                                method='auto', filter_first=None,
                                exact=False):
        """The smoothed surface of the part, as a mesh.

        docs/user/exporting.md compares the options, and lists what the
        warnings don't see.

        Args:
            isovalue: How far to move the surface inward, in the units of the
                part; negative moves it outward. 0.0 = the part itself
                (default). Needs scipy, and takes method 'cdt'.
            lowpass_cutoff: Detail finer than this is smoothed away, from 0
                to 0.5 cycles per voxel; per sample with filter_first=False
                and method 'cdt'. Lower is smoother. 0 disables filtering.
            lowpass_order: Butterworth filter order (default 4).
                Higher = sharper cutoff, more ringing near thin features.
            cache: If True, keep the mesh in self.pv_surf and return a copy
                again when the same options are asked for. Other options make
                a new mesh, which takes its place. So does a new array in
                voxel_data; changing the array in place is not noticed, and
                returns the old mesh.
            only_largest_component: If True, keep only the piece that encloses
                the most volume, with its cavities.
            target_reduction: Share of the triangles to remove, from 0 (none,
                the default) to less than 1; 0.9 leaves a tenth. The mesh
                stays closed, see voxelcad.mesh_repair.decimate().
            mc_stride: Keep every mc_stride-th sample along each axis. 1 here,
                2 in export(). A wall needs about mc_stride + 1 voxels to come
                out whole; a ThinWallWarning tells when part of the solid is
                missing from the mesh, a ClosedGapWarning when slots, holes or
                channels are closed in it. Not every loss is seen.
            method: 'auto' smooths the voxels, +1 inside and -1 outside;
                'fast_smooth' is the same. 'cdt' smooths a distance field of
                every mc_stride-th voxel, is slower and no more precise, and
                works without the compiled kernel.
            filter_first: With mc_stride above 1, smooth all voxels and then
                keep every mc_stride-th (the default). False smooths only
                those that are kept: thin walls and gaps can fall between
                them. Method 'cdt' has no such choice, except for an offset
                surface.
            exact: If True, move the mesh onto the shapes the part was made
                of: flat faces come out flat, edges sharp and rims round. What
                is only voxels, such as an array or an imported mesh, stays as
                it is, and so does a place where the shapes are finer than the
                samples. ValueError if nothing in the part is a shape.

        Returns:
            PyVista PolyData surface mesh.
        """
        mesh = self._surface_mesh(
            isovalue, lowpass_cutoff, lowpass_order, cache,
            only_largest_component, target_reduction, mc_stride, method,
            filter_first, exact)
        # The part keeps its own for the next call, whatever is done to this
        kept = mesh is self.pv_surf and not self._surf_supplied()
        return mesh.copy() if kept else mesh

    def _surface_mesh(self, isovalue, lowpass_cutoff, lowpass_order, cache,
                      only_largest_component, target_reduction, mc_stride,
                      method, filter_first, exact):
        """As render_surface_mesh(), but it can be the mesh the part keeps."""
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
        if exact:
            self._check_exact(isovalue)
        if method != 'cdt' or isovalue != 0.0:
            # 'auto' is 'fast_smooth', and an offset surface has one way
            method = 'fast_smooth' if isovalue == 0.0 else 'cdt'
        supplied = self._surf_supplied()
        if exact and cache and supplied:
            raise ValueError("This model holds a mesh that was given to it, in "
                             "pv_surf. exact=True needs one made here: add "
                             "cache=False")
        # Ensure volume is rendered
        if self.voxel_data is None and not (cache and supplied):
            self._check_mesh_fits(mc_stride, method, filter_first, isovalue,
                                  exact=exact)
            self.render_volume()
        # Everything that shapes the mesh. target_reduction does not: it is
        # applied to the cached mesh.
        options = (method, float(isovalue), float(lowpass_cutoff),
                   lowpass_order, mc_stride, bool(only_largest_component),
                   filter_first, bool(exact))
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
        self._check_mesh_fits(mc_stride, method, filter_first, isovalue,
                              exact=exact)
        # --- Surface extraction (method-dependent) ---
        # fast_smooth with fused kernel produces pv_surf directly.
        # All other paths produce 'scalar_field' for marching cubes below.
        _fused_mesh_done = False
        # Of the sampled field: from the grid's own place, and its border.
        # Every other way below drops the border at stride 1, keeps it above.
        shift, border = np.zeros(3), 0 if mc_stride == 1 else 1
        # Loss check: an offset surface (isovalue != 0) is meant to differ, so
        # there the part before the offset is checked, further down
        stats = {} if isovalue == 0.0 else None
        own_stats = None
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
            if only_largest_component and len(own_faces):
                placed = own_surf.translate(
                    np.add(self._world_origin(),
                           self.grid.voxel_size_vector / 2), inplace=False)
                own_stats.update(left_out_stats(
                    placed, largest_piece(placed), self.voxel_data,
                    self._voxel_shape, self.grid, mc_stride))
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
                if not V.any():
                    # With nothing to measure to it says -1, which is inside
                    scalar_field[:] = -1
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
        if exact and pv_surf.n_cells > 0:
            _t0 = time.time()
            points, faces = onto_shape(
                np.asarray(pv_surf.points),
                pv_surf.faces.reshape(-1, 4)[:, 1:], shape_of(self),
                self.grid.voxel_size_vector.astype('float64') * mc_stride)
            pv_surf = pv.PolyData(points, np.column_stack(
                [np.full(len(faces), 3), faces]))
            LOGGER.info(f"\t...moved onto the shapes in "
                        f"{time.time()-_t0:.2f} s ({pv_surf.n_cells} tris)")
        # Cache the full-resolution mesh before decimation
        if cache:
            self.pv_surf = pv_surf
            self._surf_cache = {'mesh': pv_surf, 'options': options,
                                'voxels': self.voxel_data, 'grid': self.grid,
                                'stats': own_stats if stats is None else stats}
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
            mode: "volume" shows the voxels, "surf" the smoothed surface.
            *args, **kwargs: The options of render_surface_mesh(), with "surf"
                only, but mc_stride is 2 if not given, as in export(). All
                others are passed to PyVista's plot().
        """
        if mode not in ("volume", "surf"):
            raise ValueError(f'mode is "volume" or "surf", got {mode!r}')
        known = inspect.signature(self.render_surface_mesh).parameters
        options = {name: kwargs.pop(name) for name in known if name in kwargs}
        if options and mode != "surf":
            raise TypeError(f'Only plot(mode="surf") takes '
                            f"{', '.join(map(repr, options))}")
        t0 = time.time()
        LOGGER.info(f"{self.__class__.__name__} -> plot(mode={mode!r})")
        kwargs['color'] = kwargs.get('color', 'white')
        if mode == "surf":
            surf = self.render_surface_mesh(**{'mc_stride': 2, **options})
            LOGGER.info(f"\tplotting surface ({surf.n_cells} tris)...")
            _t0 = time.time()
            _show(surf, args, kwargs)
            LOGGER.info(f"\t...plot completed in {time.time()-_t0:.1f} s")
        else:
            vol_mesh = self.render_volume_mesh()
            LOGGER.info(f"\tplotting volume mesh...")
            _t0 = time.time()
            _show(vol_mesh, args, kwargs)
            LOGGER.info(f"\t...plot completed in {time.time()-_t0:.1f} s")
        LOGGER.info(f"END plot, total time: {time.time()-t0:.1f} s")

    def export(self, filename, **kwargs):
        """Write the surface of the part to a .stl or .3mf file.

        Args:
            filename: Text or a path; its ending, in small letters or
                capitals, picks the format.
            **kwargs: The options of render_surface_mesh(), but mc_stride is 2
                if not given. For STL also compute_normals, True if not
                given.

        Returns:
            ExportReport: how many triangles were written, the volume that they
                enclose, that of the filled voxels, and its share. Printed, it
                is one line. A wall that came out too thin gives no warning,
                but it shows here.
        """
        t0 = time.time()
        LOGGER.info(f"{self.__class__.__name__} -> export({filename!r})")
        filename = os.fsdecode(filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext in (".stl", ".3mf"):
            known = inspect.signature(self.render_surface_mesh).parameters
            unknown = sorted(set(kwargs) - set(known) - {'compute_normals'})
            if unknown:
                raise TypeError(f"export() has no option "
                                f"{', '.join(map(repr, unknown))}")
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
            exact = kwargs.pop('exact', False)
            if method not in ('auto', 'cdt', 'fast_smooth'):
                raise ValueError(f"Unknown method {method!r}. "
                                 f"Use 'auto', 'cdt', or 'fast_smooth'.")
            _check_options(isovalue, lowpass_cutoff, lowpass_order,
                           target_reduction, mc_stride)
            filter_first = _filters_first(filter_first, method, isovalue,
                                          mc_stride, lowpass_cutoff)
            if exact:
                self._check_exact(isovalue)
            # What needs the mesh itself goes through render_surface_mesh, and
            # so does a mesh that is there already, as for 3MF
            given = cache and self._surf_supplied()
            streams = (isovalue == 0.0 and target_reduction == 0.0
                       and not only_largest and not exact and not given)
            # Lazy render guard — fused path needs packed voxel_data
            if streams or (self.voxel_data is None and not given):
                self._check_mesh_fits(mc_stride, method, filter_first,
                                      isovalue, kept=not streams, exact=exact)
            if self.voxel_data is None and not given:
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
                with whole_file(filename) as name:
                    n_tris = _fused_stl(
                        self.voxel_data, rx, ry, rz, weights,
                        vsv[0], vsv[1], vsv[2], name,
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
                report = ExportReport(
                    int(n_tris), float(stats['volume']),
                    stats['filled_voxels'] * float(np.prod(vsv.astype(float))))
            else:
                surf_mesh = self._surface_mesh(
                    isovalue=isovalue,
                    lowpass_cutoff=lowpass_cutoff,
                    lowpass_order=lowpass_order,
                    cache=cache,
                    only_largest_component=only_largest,
                    target_reduction=target_reduction,
                    mc_stride=mc_stride,
                    method=method,
                    filter_first=filter_first,
                    exact=exact,
                )
                _t0 = time.time()
                LOGGER.info(f"\tsaving STL ({surf_mesh.n_cells} tris)...")
                save_stl(surf_mesh, filename, normals=compute_normals)
                if surf_mesh.n_cells == 0:
                    _warn_empty(filename, self)
                LOGGER.info(f"\t...save completed in {time.time()-_t0:.2f} s")
                report = self._report(surf_mesh, given)
        elif ext == ".3mf":
            # The format has no normals; the defaults are those of STL
            kwargs.pop('compute_normals', None)
            given = kwargs.get('cache', True) and self._surf_supplied()
            surf_mesh = self.render_surface_mesh(
                **{'mc_stride': 2, **kwargs})
            _t0 = time.time()
            LOGGER.info(f"\tsaving 3MF ({surf_mesh.n_cells} tris)...")
            save_3mf(surf_mesh, filename)
            if surf_mesh.n_cells == 0:
                _warn_empty(filename, self)
            LOGGER.info(f"\t...save completed in {time.time()-_t0:.2f} s")
            report = self._report(surf_mesh, given)
        else:
            raise ValueError(f"export() writes .stl and .3mf files, by the "
                             f"end of the name; got {filename!r}")
        LOGGER.info(f"\t{report}")
        LOGGER.info(f"END export, total time: {time.time()-t0:.1f} s")
        return report

    def _report(self, mesh, given):
        """The ExportReport of a mesh; `given`: it was not made from voxels."""
        volume = 0.0
        if mesh.n_cells:
            mesh = mesh.triangulate()       # as the files are written
            volume = mesh_volume(mesh.points, mesh.faces.reshape(-1, 4)[:, 1:])
        return ExportReport(
            int(mesh.n_cells), volume,
            None if given else filled_volume(self.voxel_data,
                                             self.grid.voxel_size_vector))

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
        v = inputs.three("The way to translate()", v,
                         "three numbers, [x, y, z]")
        M4, M4inv = np.eye(4), np.eye(4)
        M4[:3, 3] = v
        M4inv[:3, 3] = -v
        return self._transform(M4, M4inv)

    def rotate_x(self, degrees, **kwargs):
        return self.rotate([1.0,0,0], degrees, **kwargs)

    def rotate_y(self, degrees, **kwargs):
        return self.rotate([0,1.0,0], degrees, **kwargs)

    def rotate_z(self, degrees, **kwargs):
        return self.rotate([0,0,1.0], degrees, **kwargs)

    def rotate(self, v, degrees, return_matrices=False):
        #REF: https://en.wikipedia.org/wiki/Rotation_matrix
        #    "Rotation matrix from axis and angle"
        v = inputs.three("The axis of rotate(axis, degrees)", v,
                         "three numbers, such as [0, 0, 1]")
        if not v.any():
            raise ValueError("The axis of rotate(axis, degrees) must not be "
                             "[0, 0, 0]: [0, 0, 1] turns around Z")
        inputs.number("degrees", degrees)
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
        wanted = "a number other than 0, or three of them, [x, y, z]"
        name = "The factor of scale()"
        v = inputs.three(name, v, wanted, single=True)
        if not v.all():
            raise ValueError(f"{name} must be {wanted}, got {v.tolist()}")
        m = self.apply_transformation(np.diag(v), np.diag(1.0/v))
        stretch = m._data_stretch()
        if stretch > STRETCHED_DATA and np.abs(v).max() > 1:
            inputs.warn(
                f"This part holds voxels from a mesh or an array, and scaled "
                f"up they are {stretch:.3g} times as large: their steps will "
                f"show. Scale the mesh before from_mesh(), or start from a "
                f"voxel_size {stretch:.3g} times smaller.")
        LOGGER.debug(f"scale: type={type(m).__name__}, grid={m.grid!r}")
        return m

    def apply_transformation(self, M, Minv):
        """Return the part transformed, without rendering it.

        Args:
            M: 3x3 forward transform matrix
            Minv: 3x3 inverse transform matrix
        """
        # Embed 3x3 into 4x4 homogeneous
        M4, M4inv = np.eye(4), np.eye(4)
        M4[:3, :3] = M
        M4inv[:3, :3] = Minv
        return self._transform(M4, M4inv)

    def _transform(self, M4, M4inv):
        """The part moved by a 4x4 matrix, given with its inverse."""
        return TransformedModel(self, M4, M4inv, self._grid_after(M4))

    def _grid_after(self, M4):
        """The grid for this part moved by a 4x4 matrix.

        A shape that changes its size gets one as if it had been made so, with
        a voxel of room.  The room of its own grid would change with it, and
        its faces lie on the middles of voxels.
        """
        turn = np.asarray(M4)[:3, :3]
        if (self._data_stretch() or np.allclose(
                turn.T @ turn, np.eye(3), rtol=0, atol=1e-9)):
            return self.grid.transformed(M4)
        low, high = box_after(self._own_box(), M4)
        pad = np.asarray(self.grid.voxel_size, dtype=float)
        return VoxelGrid(*zip(low - pad, high + pad),
                         voxel_size=self.grid.voxel_size)

    def _combine(self, op, sign, other):
        """self op other, evaluated when it is needed."""
        if not isinstance(other, VoxelModel):
            raise TypeError(
                f"part {sign} other: other must be a part as well, such as "
                f"Cube(5) or a | b, got {other!r}")
        _warn_if_mixed(self, other)
        result = CSGModel(self, op, other)
        if (self.voxel_data is not None and other.voxel_data is not None
                and self.grid.same_grid(other.grid)):
            # Same voxels on both sides: combine the bytes right away
            result._set_rendered(self.grid, CSGModel._BYTEWISE_OP_MAP[op](
                self.voxel_data, other.voxel_data))
        return result

    def __or__(self, other):
        return self._combine('or', '|', other)

    def __and__(self, other):
        return self._combine('and', '&', other)

    def __xor__(self, other):
        return self._combine('xor', '^', other)

    def __sub__(self, other):
        return self._combine('sub', '-', other)

    def __invert__(self):
        """What the box of the part holds besides the part."""
        from voxelcad.cube import Cube
        low, high = self._own_box()
        if not np.all(low < high):
            return self - self
        block = Cube(high - low, center=True)
        block._set_box((low - high)/2, (high - low)/2, self.grid.voxel_size)
        there, back = np.eye(4), np.eye(4)
        there[:3, 3] = (low + high)/2
        back[:3, 3] = -there[:3, 3]
        # On the grid of the part, so that its voxels stay the same ones
        result = TransformedModel(block, there, back, self.grid) - self
        result.render_volume()
        return result


def _on_part_of_grid(model, grid):
    """model.render_on_grid(), evaluated only where the model is.

    Of three hundred holes in a plate, each then takes its own few voxels and
    not those of the plate.  The grid must be widened().
    """
    part = grid.around(*model._own_box(), room=1)
    packed = model.render_on_grid(part)
    if part is grid:
        return packed
    nx, ny, nz = grid.res_vector.astype(int)
    px, py, pz = part.res_vector.astype(int)
    _, (x, y, z) = part._part_of
    whole = np.zeros(nx//8*ny*nz, dtype=np.uint8)
    whole.reshape(nz, ny, nx//8)[z:z + pz, y:y + py, x//8:(x + px)//8] = (
        packed.reshape(pz, py, px//8))
    return whole


def _without_added_columns(packed, grid, wanted):
    """The packed voxels of a widened() grid on the one it was made from."""
    if grid is wanted:
        return packed
    nx, ny, nz = grid.res_vector.astype(int)
    keep = int(wanted.res_vector[0])
    rows = packed.reshape(nz, ny, nx//8)
    # 64 slices at a time, whole bytes for any size
    return np.concatenate([
        np.packbits(np.unpackbits(rows[z:z + 64], axis=2)[:, :, :keep])
        for z in range(0, nz, 64)])


class CSGModel(VoxelModel):
    """Lazy boolean combination — defers materialization until consumption.

    At render time, all leaves render on a common grid via render_on_grid(),
    and are combined with byte-level bitwise ops.

    The voxels are those of the box around all leaves, at the finest voxel
    size; `grid` is the block of them that the result can fill, with some room.
    A large cutter therefore costs no memory.  A transform goes down to the
    leaves: shapes are evaluated in their new place, not resampled.
    """

    _BYTEWISE_OP_MAP = {
        'or':  np.bitwise_or,
        'and': np.bitwise_and,
        'xor': np.bitwise_xor,
        'sub': _without,
    }

    def __init__(self, left, op, right):
        self.left = left
        self.op = op
        self.right = right
        self._all_voxels = left._tree_grid() | right._tree_grid()
        self._box = _box_of(op, left._own_box(), right._own_box())
        self._coarsest_size = np.maximum(left._coarsest(), right._coarsest())
        self._rendered = None
        super().__init__(grid=self._all_voxels.around(*self._box))

    def _set_rendered(self, grid, packed):
        self.grid = grid
        self.voxel_data = self._rendered = packed
        self._voxel_shape = tuple(int(r) for r in grid.res_vector)

    @property
    def _is_tree(self):
        """False once voxel_data was replaced by hand: then it is the part."""
        return self.voxel_data is None or self.voxel_data is self._rendered

    def _tree_grid(self):
        return self._all_voxels if self._is_tree else self.grid

    def _own_box(self):
        return self._box if self._is_tree else self.grid.box()

    def _coarsest(self):
        return self._coarsest_size if self._is_tree else self.grid.voxel_size

    def _data_stretch(self):
        if not self._is_tree:
            return 1.0
        return max(leaf.model._data_stretch()
                   for leaf in self._plan_execution().leaves)

    def _collect_leaves(self, leaves, ops):
        """The leaf models and the operations on them, in postfix order.

        An operand is a number: from 0 on it is a leaf, and -(k + 1) is the
        result of operation k.  Not the place where the results so far end:
        the right side of a parent still adds leaves (see upstream issue #3).

        A stack of its own and no recursion: a chain can have more operations
        than Python allows calls inside each other.
        """
        refs = []                       # of what is done and has no parent yet
        todo = [(self, False)]
        while todo:
            node, sides_done = todo.pop()
            if sides_done:
                right, left = refs.pop(), refs.pop()
                ops.append((node.op, left, right))
                refs.append(-len(ops))
            elif node._is_tree:
                todo += [(node, True), (node.right, False), (node.left, False)]
            else:
                refs.append(len(leaves))
                leaves.append(LeafNode(node, node.grid))

    def _plan_execution(self):
        """Build execution plan: leaves, operations, and the grid for them."""
        plan = ExecutionPlan(common_grid=self.grid)
        self._collect_leaves(plan.leaves, plan.operations)
        return plan

    def render_volume(self):
        """Render CSG tree: all leaves on common grid, byte-level combination."""
        if self.voxel_data is not None:
            return self.voxel_data

        plan = self._plan_execution()
        _check_fits(plan.common_grid, plan.volumes_at_once())

        TIMING_START("render_volume_csg")
        self._set_rendered(plan.common_grid,
                           self._combined(plan, plan.common_grid))
        TIMING_END("render_volume_csg")
        return self.voxel_data

    def _combined(self, plan, wanted):
        """The packed voxels of the result on a grid."""
        grid = wanted.widened()
        results = {}

        def operand(ref):
            """A leaf is rendered when it is needed, a result then dropped."""
            return (results.pop(ref) if ref < 0
                    else _on_part_of_grid(plan.leaves[ref].model, grid))

        for k, (op, left, right) in enumerate(plan.operations):
            results[-(k + 1)] = self._BYTEWISE_OP_MAP[op](
                operand(left), operand(right))
        return _without_added_columns(results.popitem()[1], grid, wanted)

    def render_on_grid(self, grid, M4inv=None):
        """The parts are evaluated on the new grid, not looked up."""
        if not self._is_tree or M4inv is not None or (
                self.voxel_data is not None and self.grid.same_grid(grid)):
            return super().render_on_grid(grid, M4inv)
        return self._combined(self._plan_execution(), grid)

    def _transform(self, M4, M4inv):
        """The same operations on transformed leaves."""
        if not self._is_tree:
            return super()._transform(M4, M4inv)
        plan = self._plan_execution()
        # A part that is used twice stays one part
        moved = {id(leaf.model): leaf.model._transform(M4, M4inv)
                 for leaf in plan.leaves}
        results = {}

        def operand(ref):
            return (results.pop(ref) if ref < 0
                    else moved[id(plan.leaves[ref].model)])

        for k, (op, left, right) in enumerate(plan.operations):
            results[-(k + 1)] = CSGModel(operand(left), op, operand(right))
        return results.popitem()[1]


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

    def render_on_grid(self, grid, M4inv=None):
        """The source is evaluated on the new grid, not looked up."""
        if self._by_hand or (M4inv is None and self.voxel_data is not None
                             and self.grid.same_grid(grid)):
            return super().render_on_grid(grid, M4inv)
        return self.source.render_on_grid(
            grid, self.M4inv if M4inv is None else self.M4inv @ M4inv)

    def render_volume(self):
        """Delegate to source with inverse transform."""
        if self.voxel_data is not None:
            return self.voxel_data
        _check_fits(self.grid)
        self.voxel_data = self._rendered = self.source.render_on_grid(
            self.grid, self.M4inv)
        self._voxel_shape = tuple(int(r) for r in self.grid.res_vector)
        return self.voxel_data

    def _own_box(self):
        if self._by_hand:
            return self.grid.box()
        return box_after(self.source._own_box(), self.M4)

    def _data_stretch(self):
        if self._by_hand:
            return 1.0
        return (self.source._data_stretch()
                * float(np.linalg.norm(self.M4[:3, :3], 2)))

    def _transform(self, M4, M4inv):
        """Compose with the matrix that is there: the source stays the same."""
        if self._by_hand:
            return super()._transform(M4, M4inv)
        M4, M4inv = M4 @ self.M4, self.M4inv @ M4inv
        return TransformedModel(self.source, M4, M4inv,
                                self.source._grid_after(M4))


def union_all(models):
    u = models[0]
    for m in models[1:]:
        u |= m
    return u
