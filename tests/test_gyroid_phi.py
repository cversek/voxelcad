"""phi moves the pattern of all three gyroids by phi/(pi*lattice_param)."""
import numpy as np
import pytest

import voxelcad.environment as ENV
from voxelcad import _kernels
from voxelcad.gyroid_cube import (GyroidCube, HyperWigglyGyroidCube,
                                  WigglyGyroidCube)

SIZE, LATTICE = np.array([4.0, 3.0, 2.4]), np.array([0.9, 0.7, 1.1])


@pytest.mark.parametrize('turned', [False, True])
@pytest.mark.parametrize('cython', [True, False])
@pytest.mark.parametrize('shape', [GyroidCube, WigglyGyroidCube,
                                   HyperWigglyGyroidCube])
def test_phi_moves_the_pattern(shape, cython, turned, monkeypatch):
    """The box from 0 to SIZE cuts the same piece out of the pattern as the
    centered one, once that is moved by half of SIZE."""
    if cython and not _kernels.CYTHON_AVAILABLE:
        pytest.skip("needs the kernel")
    monkeypatch.setattr(ENV, 'use_cython', cython)

    def voxels(**options):
        part = shape(SIZE, lattice_param=LATTICE, thresh1=-0.4, thresh2=0.5,
                     voxel_size=0.1, **options)
        if turned:
            part = part.rotate_x(90)
        part.render_volume()
        return part._unpack_volume()

    moved = voxels(center=True, phi=np.pi*LATTICE*SIZE/2)
    corner, still = voxels(), voxels(center=True)
    # A voxel or two can lie on the surface itself, to the last digit
    assert np.count_nonzero(moved != corner) <= 3
    assert np.count_nonzero(moved != still) > 0.1*moved.size
