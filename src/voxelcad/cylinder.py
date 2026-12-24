import numpy as np

import voxelcad.environment as ENV

from voxelcad import inputs
from voxelcad.voxel_model import VoxelModel
from voxelcad.shape_tree import Cone
from voxelcad._kernels import evaluate_and_pack_cylinder

from voxelcad.debug import currentframe, DEBUG_TAG, DEBUG_EMBED, TIMING_START, TIMING_END

class Cylinder(VoxelModel):
    """A cylinder or a cone, with its axis on z.

    Args:
        h: Height in mm.
        r: Radius in mm. Give either r, or r1 and r2.
        r1: Radius at the bottom, for a cone; 0 makes a point.
        r2: Radius at the top.
        center: True puts the middle at the origin, False (the default) the
            bottom at z = 0.
        voxel_size: Edge length of a voxel in mm, one number or three. Default
            None: voxelcad.ENV.voxel_size, which is 0.01 unless you set it.
    """

    def __init__(self,h,r=None, r1=None, r2=None, center=False, voxel_size=None, **kwargs):
        super().__init__(**kwargs)
        inputs.positive("h", h)
        if r is not None:
            if r1 is not None or r2 is not None:
                raise ValueError(f"Give Cylinder r, or r1 and r2 for a cone, "
                                 f"not both; got r={r!r}, r1={r1!r}, r2={r2!r}")
            inputs.positive("r", r)
            r1 = r2 = r
        elif r1 is None or r2 is None:
            raise ValueError(f"Cylinder needs a radius: Cylinder(h, r=3), or "
                             f"r1 and r2 for a cone; got r1={r1!r}, r2={r2!r}")
        else:
            inputs.positive("r1", r1, or_zero=True)
            inputs.positive("r2", r2, or_zero=True)
            inputs.positive("The larger one of r1 and r2", max(r1, r2))
        inputs.flag("center", center)
        self.h = h
        self.r1 = r1
        self.r2 = r2
        r_max = max(r1, r2)
        self.size_vector = np.array((2*r_max,2*r_max,h))
        inputs.second_is_voxel_size(voxel_size, self.size_vector)
        self.center = center
        # X and Y are always centered
        low, room = -self.size_vector/2, 0.0
        if not self.center:
            low[2] = 0
            # More than it needs, but a narrower grid would shift its voxels,
            # and every exported cylinder with them
            room = np.array((r_max, r_max, 0.0))
        self._set_box(low, low + self.size_vector, voxel_size, room)

    def _formula(self):
        return Cone(self.grid.compute_center_vector(), self.h, self.r1, self.r2)

    def _render_cython(self, grid, M4inv=None):
        """Cython fused evaluate-and-pack for cylinder geometry."""
        if evaluate_and_pack_cylinder is None:
            if ENV.use_cython:
                import warnings
                warnings.warn(
                    "Cylinder: Cython kernel unavailable, falling back to NumPy",
                    RuntimeWarning, stacklevel=3,
                )
            return self._render_numpy(grid, M4inv)
        TIMING_START("cylinder_render_cython")
        xcc, ycc, zcc = grid.compute_cell_center_ranges()
        cx, cy, cz = self.grid.compute_center_vector()
        result = evaluate_and_pack_cylinder(
            xcc, ycc, zcc, cx, cy, cz,
            self.h, self.r1, self.r2,
            M4inv=M4inv,
        )
        TIMING_END("cylinder_render_cython")
        return result

    def _render_numpy(self, grid, M4inv=None):
        """NumPy per-slice geometry evaluation for cylinder."""
        TIMING_START("cylinder_render_numpy")
        cx, cy, cz = self.grid.compute_center_vector()
        h = self.h
        r1 = self.r1
        r2 = self.r2
        rx, ry, rz = [int(r) for r in grid.res_vector]
        V = np.zeros((rx, ry, rz), dtype='bool', order='F')
        for X_2d, Y_2d, z_val, k in grid.iter_slices():
            if M4inv is not None:
                Z_2d = np.full_like(X_2d, z_val)
                Xp = M4inv[0,0]*X_2d + M4inv[0,1]*Y_2d + M4inv[0,2]*Z_2d + M4inv[0,3]
                Yp = M4inv[1,0]*X_2d + M4inv[1,1]*Y_2d + M4inv[1,2]*Z_2d + M4inv[1,3]
                Zp = M4inv[2,0]*X_2d + M4inv[2,1]*Y_2d + M4inv[2,2]*Z_2d + M4inv[2,3]
            else:
                Xp, Yp, Zp = X_2d, Y_2d, z_val
            Xc = Xp - cx
            Yc = Yp - cy
            Zc = Zp - cz
            Pz = Zc/h + 0.5
            R = r1*(1.0-Pz) + r2*Pz
            V[:, :, k] = (Xc**2 + Yc**2 <= R**2) & ((0.0 <= Pz) & (Pz <= 1.0))
        result = np.packbits(V.ravel(order='F'), bitorder='big')
        TIMING_END("cylinder_render_numpy")
        return result

################################################################################
# TEST CODE
################################################################################
if __name__ == "__main__":
    M = Cylinder(10,r1=5,r2=2,res=128)
