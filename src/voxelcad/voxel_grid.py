import copy

import numpy as np
import pyvista as pv

from voxelcad.debug import create_logger, currentframe, DEBUG_TAG, DEBUG_EMBED, MEMORY_USAGE

import voxelcad.environment as ENV
from voxelcad import inputs

# PyVista 0.43+ renamed UniformGrid to ImageData
_PVGridBase = getattr(pv, 'ImageData', None) or pv.UniformGrid

class UniformGrid(_PVGridBase):
    #overload plots with some helpful defaults
    def plot(volume=True, opacity="sigmoid", cmap="coolwarm",*args,**kwargs):
        kwargs['volume']  = volume
        kwargs['opacity'] = opacity
        kwargs['cmap']    = cmap
        super().plot(*args,**kwargs)

#: Sizes closer than this, relatively, are the same size
SAME_SIZE = 1e-6

#: Grids closer than this share of a voxel lie in the same place
SAME_PLACE = 1e-3

#: Voxels kept empty around a part, so that its surface comes out the same with
#: and without what is left out.  Enough for mc_stride up to 4.
ROOM = 4
#: What is left out is a multiple of this many voxels: a coarse mc_stride then
#: samples the same voxels, and the kernels can share out whole bytes.
BLOCK = 8


def box_after(box, M4):
    """The box around a box that was moved by the 4x4 matrix M4."""
    corners = np.array([[box[i][0], box[j][1], box[k][2], 1.0]
                        for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    moved = (corners @ np.asarray(M4).T)[:, :3]
    return np.array((moved.min(axis=0), moved.max(axis=0)))


class VoxelGrid:
    """Box of voxels between xlim, ylim and zlim.

    The limits are exact.  Each axis holds a whole number of voxels, rounded
    up, so a voxel can be a little smaller than the size asked for:
      voxel_size         the requested size (an upper bound)
      voxel_size_vector  the real edge lengths, (limits) / res_vector
    Coordinates come from voxel_size_vector.  A grid derived from another one
    starts from voxel_size, or it would get finer at every step.
    """
    # (grid, first voxel) that this one is a part of, see block()
    _part_of = None

    def __init__(self,xlim,ylim,zlim,voxel_size):
        for name, lim in zip(('xlim', 'ylim', 'zlim'), (xlim, ylim, zlim)):
            if np.shape(lim) != (2,) or not (
                    np.isfinite(lim).all() and lim[0] < lim[1]):
                raise ValueError(f"{name} must be two numbers, the lower one "
                                 f"first, got {lim!r}")
        self.xlim = np.array(xlim)
        self.ylim = np.array(ylim)
        self.zlim = np.array(zlim)
        #format the voxel size
        if voxel_size is None:
            voxel_size = ENV.voxel_size
        self.voxel_size = vs = inputs.voxel_size(voxel_size).astype('float32')
        #derive the resolution vector to best approximate the voxel size
        sv = self.compute_size_vector()
        #DEBUG_TAG(currentframe());DEBUG_EMBED(local_ns=locals(),global_ns=globals(),exit=False)
        #a float32 size is up to 6e-8 off, so 8.4/0.7 gives 12.0000002: that
        #is twelve voxels, not thirteen
        self.res_vector  = np.maximum(1, np.ceil(sv/vs*(1 - SAME_SIZE))).astype('uint')
        self.voxel_size_vector = (sv/self.res_vector).astype('float32')

    def same_grid(self, other):
        """Check if another VoxelGrid has identical geometry.

        Returns True when origin, voxel_size, and resolution all match,
        meaning packed voxel_data arrays are directly compatible for
        byte-level boolean operations.
        """
        # A share of the voxel, wherever the part is: allclose() would allow
        # more the farther out, half a voxel at 50000
        near = SAME_PLACE * self.voxel_size_vector
        return (np.array_equal(self.res_vector, other.res_vector)
                and bool(np.all(np.abs(self.box() - other.box()) <= near)))

    def compatible_grid(self, other):
        """Check if another VoxelGrid has compatible voxel sizing.

        Returns True when the requested voxel sizes match (within tolerance),
        meaning both grids can be rendered onto a common union grid
        and combined with byte-level boolean operations.

        Note: same_grid() implies compatible_grid(), but compatible_grid()
        allows different bounding boxes.
        """
        return np.allclose(self.voxel_size, other.voxel_size)

    def compute_size_vector(self):
        x0,x1 = self.xlim; y0,y1 = self.ylim; z0,z1 = self.zlim
        return np.array((x1-x0,y1-y0,z1-z0))

    def compute_center_vector(self):
        x0,x1 = self.xlim; y0,y1 = self.ylim; z0,z1 = self.zlim
        return np.array(((x0+x1)/2,(y0+y1)/2,(z0+z1)/2))

    def compute_box_corner_vectors(self):
        x0,x1 = self.xlim
        y0,y1 = self.ylim
        z0,z1 = self.zlim
        C = np.array((
            (x0,y0,z0),
            (x1,y0,z0),
            (x0,y1,z0),
            (x1,y1,z0),
            (x0,y0,z1),
            (x1,y0,z1),
            (x0,y1,z1),
            (x1,y1,z1)
        ))
        return C

    def compute_cell_center_ranges(self):
        """Compute cell-center coordinate ranges for each axis.

        Returns (xcc, ycc, zcc) where each is a 1D array of cell centers.
        """
        if self._part_of is not None:
            whole, start = self._part_of
            size = whole.compute_size_vector()/whole.res_vector
            cells = []
            for c, a, n, d in zip(whole.compute_cell_center_ranges(), start,
                                  self.res_vector.astype(int), size):
                past = np.arange(1, a + n - len(c) + 1)     # see widened()
                cells.append(np.concatenate((c, c[-1] + past*d))[a:a + n])
            return tuple(cells)
        rx,ry,rz    = self.res_vector
        vsx,vsy,vsz = self.compute_size_vector()/self.res_vector
        x0,x1 = self.xlim; y0,y1 = self.ylim; z0,z1 = self.zlim
        xcc = np.linspace(x0+vsx/2.0, x1-vsx/2.0, int(rx))
        ycc = np.linspace(y0+vsy/2.0, y1-vsy/2.0, int(ry))
        zcc = np.linspace(z0+vsz/2.0, z1-vsz/2.0, int(rz))
        return xcc, ycc, zcc

    def iter_slices(self):
        """Yield (X_2d, Y_2d, z_val, k) for each Z-level.

        X_2d and Y_2d are 2D coordinate arrays of shape (rx, ry).
        z_val is the scalar z coordinate for this slice.
        k is the Z-index (0-based).

        Memory: only 2D arrays (~16 MB at 1024^2) instead of 3D (~24 GB at 1024^3).
        """
        xcc, ycc, zcc = self.compute_cell_center_ranges()
        # pre-allocate 2D coordinate grids (reused each iteration)
        X_2d, Y_2d = np.meshgrid(xcc, ycc, indexing='ij')
        for k, z_val in enumerate(zcc):
            yield X_2d, Y_2d, z_val, k

    def __or__(self, other): #union
        #minimin, maximax
        xlim = (min(self.xlim[0],other.xlim[0]),
                max(self.xlim[1],other.xlim[1]))
        ylim = (min(self.ylim[0],other.ylim[0]),
                max(self.ylim[1],other.ylim[1]))
        zlim = (min(self.zlim[0],other.zlim[0]),
                max(self.zlim[1],other.zlim[1]))
        #DEBUG_TAG(currentframe());DEBUG_EMBED(local_ns=locals(),global_ns=globals(),exit=False)
        return VoxelGrid._construct_new_bounding_grid(self,other,xlim,ylim,zlim)


    def __and__(self, other): #intersection
        #maximin, minimax
        xlim = (max(self.xlim[0],other.xlim[0]),
                min(self.xlim[1],other.xlim[1]))
        ylim = (max(self.ylim[0],other.ylim[0]),
                min(self.ylim[1],other.ylim[1]))
        zlim = (max(self.zlim[0],other.zlim[0]),
                min(self.zlim[1],other.zlim[1]))
        #boxes that miss each other share nothing: keep one voxel, just past
        #the end of one of them, where the intersection is empty
        finest = np.minimum(self.voxel_size, other.voxel_size)
        xlim, ylim, zlim = (lim if lim[0] < lim[1] else (lim[0], lim[0] + float(vs))
                            for lim, vs in zip((xlim, ylim, zlim), finest))
        return VoxelGrid._construct_new_bounding_grid(self,other,xlim,ylim,zlim)

    def block(self, start, stop):
        """The voxels from start up to stop, as a grid of their own.

        Their centers are the very numbers of this grid, so a shape fills the
        same voxels on both.
        """
        res = self.res_vector.astype(int)
        start, stop = np.asarray(start, int), np.asarray(stop, int)
        if not start.any() and np.array_equal(stop, res):
            return self
        low, _ = self.box()
        size = self.compute_size_vector()/res
        part = copy.copy(self)
        part.xlim, part.ylim, part.zlim = np.column_stack(
            (low + start*size, low + stop*size))
        part.res_vector = (stop - start).astype('uint')
        part._part_of = (self, start)
        return part

    def widened(self):
        """This grid, with voxels added in x up to a multiple of eight.

        Each row of voxels then begins with a byte of its own, and so do those
        of a block that around() gives.
        """
        res = self.res_vector.astype(int)
        return self.block(np.zeros(3), (-(-res[0]//8)*8, res[1], res[2]))

    def around(self, low, high, room=ROOM):
        """The block of this grid that holds a box and some room around it.

        For a box that is empty, low above high, or that misses this grid, it
        is the first few voxels.
        """
        res = self.res_vector.astype(int)
        if np.all(low <= high):
            corner, _ = self.box()
            size = self.compute_size_vector()/res
            start = np.floor((low - corner)/size).astype(int) - room
            start = np.maximum(start//BLOCK*BLOCK, 0)
            stop = np.ceil((high - corner)/size).astype(int) + room
            stop = np.minimum(start + -(-(stop - start)//BLOCK)*BLOCK, res)
            if np.all(start < stop):
                return self.block(start, stop)
        return self.block(np.zeros(3), np.minimum(res, BLOCK))

    def box(self):
        """Lowest and highest corner."""
        return np.array((self.xlim, self.ylim, self.zlim), dtype=float).T

    def transformed(self, M4):
        """Grid of the same voxel size around this one, moved by M4."""
        return VoxelGrid(*box_after(self.box(), M4).T,
                         voxel_size=self.voxel_size)

    @classmethod
    def _construct_new_bounding_grid(cls,grid1,grid2,xlim,ylim,zlim):
        #compute new size vector
        sv = np.array((xlim[1]-xlim[0],ylim[1]-ylim[0],zlim[1]-zlim[0]))
        #preserve voxel size of the finest elements
        new_vs = np.minimum(grid1.voxel_size, grid2.voxel_size)
        #DEBUG_TAG(currentframe());DEBUG_EMBED(local_ns=locals(),global_ns=globals(),exit=False)
        return cls(xlim,ylim,zlim,new_vs)

    def __repr__(self):
        s = self
        return f"VoxelGrid(xlim={s.xlim},ylim={s.ylim},zlim={s.zlim},voxel_size={s.voxel_size})"
