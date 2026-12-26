import numpy as np
from numpy import sin, cos, tan, pi

import voxelcad.environment as ENV

from voxelcad.debug import currentframe, DEBUG_TAG, DEBUG_EMBED, TIMING_START, TIMING_END
from voxelcad._kernels import (
    evaluate_and_pack_gyroid,
    evaluate_and_pack_wiggly_gyroid,
    evaluate_and_pack_hyperwiggly_gyroid,
)

from voxelcad import inputs
from voxelcad.cube import Cube
from voxelcad.shape_tree import Sheet


def _gyroid(x, y, z):
    return cos(x)*sin(y) + cos(y)*sin(z) + cos(z)*sin(x)


def _gyroid_slope(x, y, z):
    return (cos(z)*cos(x) - sin(x)*sin(y), cos(x)*cos(y) - sin(y)*sin(z),
            cos(y)*cos(z) - sin(z)*sin(x))


def _shifted(function, phi):
    """The function of three angles, each moved on by its phi."""
    return lambda x, y, z: function(x + phi[0], y + phi[1], z + phi[2])


def _wiggled(side, freq, amp, expon, finer):
    """The gyroid function with its angles shifted along its slope, to one side
    (1) or the other (-1); `finer` adds the ripples of the hyper-wiggly one."""
    def ripple(a, b):
        low = amp*(cos(a)*sin(b))**expon
        if finer:
            low = low + 0.5*amp*(cos(3*a)*sin(3*b))**(expon + 1)
        return low

    def F(x, y, z):
        bx, by, bz = freq*x, freq*y, freq*z
        dx, dy, dz = _gyroid_slope(x, y, z)
        return _gyroid(x + side*ripple(by, bz)*dx, y + side*ripple(bz, bx)*dy,
                       z + side*ripple(bx, by)*dz)
    return F


class GyroidCube(Cube):
    """A box filled with a gyroid, a lattice of curved walls.

    Filled is thresh1 < F < thresh2, for
    F = cos(X)*sin(Y) + cos(Y)*sin(Z) + cos(Z)*sin(X) - structure_param
    and X = pi*lattice_param[0]*x + phi[0], likewise Y and Z.  A wall between
    -t and t is about 0.41*t/lattice_param mm thick.

    Args:
        size: Edge length of the box in mm, or its three sides [x, y, z].
        lattice_param: Cells for each 2 mm, one number or three. A cell is
            2/lattice_param mm long; the default of 1 makes cells of 2 mm.
        structure_param: Makes one channel wider and the other narrower;
            default 0, both the same.
        phi: Shift of the pattern along x, y and z, in radians; 2*pi is one
            cell. Default [0, 0, 0].
        thresh1: Lower threshold, or without thresh2 the upper one, with 0 as
            the lower. No unit, F goes from -1.5 to 1.5. Default 1.
        thresh2: Upper threshold, above thresh1. Default None.
        **kwargs: voxel_size and center, as for Cube.
    """

    def __init__(self, size,
                 lattice_param = [1.0,1.0,1.0],
                 structure_param=0.0,
                 phi = [0.0,0.0,0.0],
                 thresh1=1.0,
                 thresh2=None,
                 **kwargs):
        super().__init__(size, **kwargs)
        self.lattice_param = inputs.three(
            "lattice_param", lattice_param, "a number, or three of them",
            single=True)
        if thresh1 is None:
            raise ValueError("A gyroid needs thresh1; without thresh2 it "
                             "fills 0 < F < thresh1")
        lower, upper = (0, thresh1) if thresh2 is None else (thresh1, thresh2)
        if not lower < upper:
            raise ValueError(
                f"A gyroid fills thresh1 < F < thresh2, or 0 < F < thresh1 "
                f"without thresh2; nothing is between {lower} and {upper}")
        self.structure_param = structure_param
        self.phi = phi
        self.thresh1 = thresh1
        self.thresh2 = thresh2

    def _levels(self):
        """The two values of the gyroid function the solid lies between."""
        if self.thresh2 is None:
            low, high = 0.0, self.thresh1
        else:
            low, high = self.thresh1, self.thresh2
        return low + self.structure_param, high + self.structure_param

    def _formula(self):
        sheet = Sheet(_shifted(_gyroid, self.phi), pi * self.lattice_param,
                      *self._levels(),
                      slope=_shifted(_gyroid_slope, self.phi))
        return 'and', sheet, super()._formula()

    def _render_cython(self, grid, M4inv=None):
        """Cython fused evaluate-and-pack for gyroid geometry."""
        if evaluate_and_pack_gyroid is None:
            if ENV.use_cython:
                import warnings
                warnings.warn(
                    "GyroidCube: Cython kernel unavailable, falling back to NumPy",
                    RuntimeWarning, stacklevel=3,
                )
            return self._render_numpy(grid, M4inv)
        TIMING_START("gyroid_render_cython")
        xcc, ycc, zcc = grid.compute_cell_center_ranges()
        cx, cy, cz = self.grid.compute_center_vector()
        sx, sy, sz = self.size
        a = pi * self.lattice_param
        result = evaluate_and_pack_gyroid(
            xcc, ycc, zcc, cx, cy, cz,
            sx / 2.0, sy / 2.0, sz / 2.0,
            a[0], a[1], a[2],
            self.phi[0], self.phi[1], self.phi[2],
            self.structure_param,
            self.thresh1 if self.thresh1 is not None else 0.0,
            self.thresh2 if self.thresh2 is not None else 0.0,
            1 if (self.thresh1 is not None and self.thresh2 is not None) else 0,
            M4inv=M4inv,
        )
        TIMING_END("gyroid_render_cython")
        return result

    def _render_numpy(self, grid, M4inv=None):
        """NumPy per-slice geometry evaluation for gyroid."""
        TIMING_START("gyroid_render_numpy")
        cx, cy, cz = self.grid.compute_center_vector()
        sx, sy, sz = self.size
        hsx, hsy, hsz = sx/2, sy/2, sz/2
        a = pi * self.lattice_param
        phi = self.phi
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
            Xa = Xp * a[0]
            Ya = Yp * a[1]
            Za = Zp * a[2]
            F = cos(Xa + phi[0])*sin(Ya + phi[1]) +\
                cos(Ya + phi[1])*sin(Za + phi[2]) +\
                cos(Za + phi[2])*sin(Xa + phi[0]) - self.structure_param
            if self.thresh1 is not None and self.thresh2 is not None:
                Vslice = ((F > self.thresh1) & (F < self.thresh2))
            elif self.thresh1 is not None:
                Vslice = (F > 0) & (F < self.thresh1)
            else:
                raise ValueError("Either or both thresh1, thresh2 should not be None")
            # Intersect with cube bounds
            Vslice &= ((np.abs(Xp-cx) <= hsx) &
                        (np.abs(Yp-cy) <= hsy) &
                        (np.abs(Zp-cz) <= hsz))
            V[:, :, k] = Vslice
        result = np.packbits(V.ravel(order='F'), bitorder='big')
        TIMING_END("gyroid_render_numpy")
        return result

class WigglyGyroidCube(GyroidCube):
    """A gyroid whose wall is pushed out in waves to both sides.

    Args:
        size: Edge length of the box in mm, or its three sides [x, y, z].
        w_freq: Waves for each wave of the gyroid itself; default 5.
        w_expon: How sharp the waves are, a whole number from 1 on;
            default 3.
        w_amp: How far they push the wall, in units of
            1/(pi*lattice_param) mm; default 0.5.
        **kwargs: As for GyroidCube. thresh1 and thresh2 must both be given.
    """

    def __init__(self, size,
                 w_freq   = 5,
                 w_expon  = 3,
                 w_amp    = 0.5,
                 **kwargs):
        super().__init__(size,**kwargs)
        if self.thresh1 is None or self.thresh2 is None:
            raise ValueError(
                "WigglyGyroidCube requires both thresh1 and thresh2. "
                "Example: WigglyGyroidCube(10, thresh1=-0.5, thresh2=0.5)"
            )
        self.w_freq   = w_freq
        self.w_expon  = inputs.whole("w_expon", w_expon)
        self.w_amp    = w_amp

    def _formula(self, finer=False):
        sheets = [Sheet(_shifted(_wiggled(side, self.w_freq, self.w_amp,
                                          self.w_expon, finer), self.phi),
                        pi * self.lattice_param, *self._levels())
                  for side in (-1, 1)]
        return 'and', ('or', *sheets), Cube._formula(self)

    def _render_cython(self, grid, M4inv=None):
        """Cython fused evaluate-and-pack for wiggly gyroid geometry."""
        if evaluate_and_pack_wiggly_gyroid is None:
            if ENV.use_cython:
                import warnings
                warnings.warn(
                    "WigglyGyroidCube: Cython kernel unavailable, falling back to NumPy",
                    RuntimeWarning, stacklevel=3,
                )
            return self._render_numpy(grid, M4inv)
        TIMING_START("wiggly_gyroid_render_cython")
        xcc, ycc, zcc = grid.compute_cell_center_ranges()
        cx, cy, cz = self.grid.compute_center_vector()
        sx, sy, sz = self.size
        a = pi * self.lattice_param
        result = evaluate_and_pack_wiggly_gyroid(
            xcc, ycc, zcc, cx, cy, cz,
            sx / 2.0, sy / 2.0, sz / 2.0,
            a[0], a[1], a[2],
            self.phi[0], self.phi[1], self.phi[2],
            self.structure_param, self.thresh1, self.thresh2,
            self.w_freq, self.w_amp, self.w_expon,
            M4inv=M4inv,
        )
        TIMING_END("wiggly_gyroid_render_cython")
        return result

    def _render_numpy(self, grid, M4inv=None):
        """NumPy per-slice geometry evaluation for wiggly gyroid."""
        TIMING_START("wiggly_gyroid_render_numpy")
        cx, cy, cz = self.grid.compute_center_vector()
        sx, sy, sz = self.size
        hsx, hsy, hsz = sx/2, sy/2, sz/2
        a = pi * self.lattice_param
        b = self.w_freq
        p = self.w_expon
        Aw = self.w_amp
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
            Xa = Xp * a[0] + self.phi[0]
            Ya = Yp * a[1] + self.phi[1]
            Za = Zp * a[2] + self.phi[2]
            cosX = cos(Xa);cosY = cos(Ya);cosZ = cos(Za)
            sinX = sin(Xa);sinY = sin(Ya);sinZ = sin(Za)
            bX = b*Xa; bY = b*Ya; bZ = b*Za
            gradX = cosZ*cosX - sinX*sinY
            gradY = cosX*cosY - sinY*sinZ
            gradZ = cosY*cosZ - sinZ*sinX
            wx = Aw*(cos(bY)*sin(bZ))**p
            wy = Aw*(sin(bX)*cos(bZ))**p
            wz = Aw*(cos(bX)*sin(bY))**p
            Ffunc = lambda x,y,z: cos(x)*sin(y) + cos(y)*sin(z) + cos(z)*sin(x) - self.structure_param
            Fw1 = Ffunc(Xa - wx*gradX, Ya - wy*gradY, Za - wz*gradZ)
            Fw2 = Ffunc(Xa + wx*gradX, Ya + wy*gradY, Za + wz*gradZ)
            if self.thresh1 is not None and self.thresh2 is not None:
                Vslice = ((Fw1 > self.thresh1) & (Fw1 < self.thresh2)) | ((Fw2 > self.thresh1) & (Fw2 < self.thresh2))
            else:
                raise ValueError("Either or both thresh1, thresh2 should not be None")
            # Intersect with cube bounds
            Vslice &= ((np.abs(Xp-cx) <= hsx) &
                        (np.abs(Yp-cy) <= hsy) &
                        (np.abs(Zp-cz) <= hsz))
            V[:, :, k] = Vslice
        result = np.packbits(V.ravel(order='F'), bitorder='big')
        TIMING_END("wiggly_gyroid_render_numpy")
        return result


class HyperWigglyGyroidCube(GyroidCube):
    """A WigglyGyroidCube with finer waves on top of the others.

    Args:
        size: Edge length of the box in mm, or its three sides [x, y, z].
        w_freq: Waves for each wave of the gyroid itself; default 5.
        w_expon: How sharp the waves are, a whole number from 1 on;
            default 3.
        w_amp: How far they push the wall, in units of
            1/(pi*lattice_param) mm; default 0.5.
        **kwargs: As for GyroidCube. thresh1 and thresh2 must both be given.
    """

    def __init__(self, size,
                 w_freq   = 5,
                 w_expon  = 3,
                 w_amp    = 0.5,
                 **kwargs):
        super().__init__(size,**kwargs)
        if self.thresh1 is None or self.thresh2 is None:
            raise ValueError(
                "HyperWigglyGyroidCube requires both thresh1 and thresh2. "
                "Example: HyperWigglyGyroidCube(10, thresh1=-0.5, thresh2=0.5)"
            )
        self.w_freq   = w_freq
        self.w_expon  = inputs.whole("w_expon", w_expon)
        self.w_amp    = w_amp

    def _formula(self):
        return WigglyGyroidCube._formula(self, finer=True)

    def _render_cython(self, grid, M4inv=None):
        """Cython fused evaluate-and-pack for hyper-wiggly gyroid geometry."""
        if evaluate_and_pack_hyperwiggly_gyroid is None:
            if ENV.use_cython:
                import warnings
                warnings.warn(
                    "HyperWigglyGyroidCube: Cython kernel unavailable, falling back to NumPy",
                    RuntimeWarning, stacklevel=3,
                )
            return self._render_numpy(grid, M4inv)
        TIMING_START("hyperwiggly_gyroid_render_cython")
        xcc, ycc, zcc = grid.compute_cell_center_ranges()
        cx, cy, cz = self.grid.compute_center_vector()
        sx, sy, sz = self.size
        a = pi * self.lattice_param
        result = evaluate_and_pack_hyperwiggly_gyroid(
            xcc, ycc, zcc, cx, cy, cz,
            sx / 2.0, sy / 2.0, sz / 2.0,
            a[0], a[1], a[2],
            self.phi[0], self.phi[1], self.phi[2],
            self.structure_param, self.thresh1, self.thresh2,
            self.w_freq, self.w_amp, self.w_expon,
            M4inv=M4inv,
        )
        TIMING_END("hyperwiggly_gyroid_render_cython")
        return result

    def _render_numpy(self, grid, M4inv=None):
        """NumPy per-slice geometry evaluation for hyper-wiggly gyroid."""
        TIMING_START("hyperwiggly_gyroid_render_numpy")
        cx, cy, cz = self.grid.compute_center_vector()
        sx, sy, sz = self.size
        hsx, hsy, hsz = sx/2, sy/2, sz/2
        a = pi * self.lattice_param
        b = self.w_freq
        p = self.w_expon
        Aw = self.w_amp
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
            Xa = Xp * a[0] + self.phi[0]
            Ya = Yp * a[1] + self.phi[1]
            Za = Zp * a[2] + self.phi[2]
            cosX = cos(Xa);cosY = cos(Ya);cosZ = cos(Za)
            sinX = sin(Xa);sinY = sin(Ya);sinZ = sin(Za)
            bX = b*Xa; bY = b*Ya; bZ = b*Za
            gradX = cosZ*cosX - sinX*sinY
            gradY = cosX*cosY - sinY*sinZ
            gradZ = cosY*cosZ - sinZ*sinX
            wx = Aw*(cos(bY)*sin(bZ))**p + 0.5*Aw*(cos(3*bY)*sin(3*bZ))**(p+1)
            wy = Aw*(sin(bX)*cos(bZ))**p + 0.5*Aw*(sin(3*bX)*cos(3*bZ))**(p+1)
            wz = Aw*(cos(bX)*sin(bY))**p + 0.5*Aw*(cos(3*bX)*sin(3*bY))**(p+1)
            Ffunc = lambda x,y,z: cos(x)*sin(y) + cos(y)*sin(z) + cos(z)*sin(x) - self.structure_param
            Fw1 = Ffunc(Xa - wx*gradX, Ya - wy*gradY, Za - wz*gradZ)
            Fw2 = Ffunc(Xa + wx*gradX, Ya + wy*gradY, Za + wz*gradZ)
            if self.thresh1 is not None and self.thresh2 is not None:
                Vslice = ((Fw1 > self.thresh1) & (Fw1 < self.thresh2)) | ((Fw2 > self.thresh1) & (Fw2 < self.thresh2))
            else:
                raise ValueError("Either or both thresh1, thresh2 should not be None")
            # Intersect with cube bounds
            Vslice &= ((np.abs(Xp-cx) <= hsx) &
                        (np.abs(Yp-cy) <= hsy) &
                        (np.abs(Zp-cz) <= hsz))
            V[:, :, k] = Vslice
        result = np.packbits(V.ravel(order='F'), bitorder='big')
        TIMING_END("hyperwiggly_gyroid_render_numpy")
        return result

################################################################################
# TEST CODE
################################################################################
if __name__ == "__main__":
    M = GyroidCube(10,thresh1=-0.1,thresh2=0.1,res=32)
    M.plot(show=True)
    M.export("test_model_gyroidcube10_thresh-0p1_to_0p1.stl")
