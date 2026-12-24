# Extension Guide

How to add a shape. A shape is a subclass of `VoxelModel` that says where it is and which voxels are inside. Transforms, booleans, export and checks then work by themselves.

## The Class

This is all of `src/voxelcad/torus.py`:

```python
import numpy as np

from voxelcad import inputs
from voxelcad.voxel_model import VoxelModel


class Torus(VoxelModel):
    """A ring around Z: R to the middle of the tube, r the radius of the tube."""

    def __init__(self, R, r, voxel_size=None, **kwargs):
        super().__init__(**kwargs)
        inputs.positive("R", R)
        inputs.positive("r", r)
        self.R = R
        self.r = r
        high = np.array([R + r, R + r, r])
        self._set_box(-high, high, voxel_size)

    def _render_numpy(self, grid, M4inv=None):
        cx, cy, cz = self.grid.compute_center_vector()
        V = np.zeros(grid.res_vector.astype(int), dtype=bool, order='F')
        for X, Y, z, k in grid.iter_slices():
            x, y = X, Y
            if M4inv is not None:
                x, y, z = (m[0]*X + m[1]*Y + m[2]*z + m[3] for m in M4inv[:3])
            from_ring = np.hypot(x - cx, y - cy) - self.R
            V[:, :, k] = from_ring**2 + (z - cz)**2 <= self.r**2
        return np.packbits(V.ravel(order='F'))

    def _render_cython(self, grid, M4inv=None):
        return self._render_numpy(grid, M4inv)      # until there is a kernel
```

What it has to keep to:

- **`_set_box(low, high, voxel_size)`** takes the box of the shape and makes `self.grid`, one voxel larger on each side. No voxel outside the box may be filled: a boolean does not look there.
- **`grid` is not `self.grid`.** The voxels to evaluate come as an argument: a part of the grid of a boolean, or a grid around the turned shape. `self.grid` gives only the middle of the shape.
- **`M4inv`** takes a voxel's place back to where the shape was before it was transformed; None means no transform. See [Transforms](../architecture/optimization-system.md#transforms).
- **The result** is a packed array of `uint8`, x fastest, the first voxel in the highest bit: see [Storage Format](../architecture/storage-format.md). Make the boolean array with `order='F'`, or `ravel` copies it and takes twice the memory.
- **Override both methods.** `_render_cython` is called unless the kernel is missing or `ENV.use_cython` is off, and the one inherited looks up voxels that a new shape does not have.
- **Refuse what makes no sense** with the functions of `voxelcad.inputs`, which say what is expected.

Then add `from voxelcad.torus import Torus` to `src/voxelcad/__init__.py`.

## A Kernel

A compiled kernel is [4 to 40 times faster](../user/performance-guide.md#the-compiled-kernel). Take `evaluate_and_pack_sphere` in `_kernels/_fused_parallel.pyx` as the pattern, and [Adding a Kernel](build-system.md#adding-a-kernel) for where to name it. In the class, `_render_cython` calls it, or falls back with a warning:

```python
    def _render_cython(self, grid, M4inv=None):
        if evaluate_and_pack_torus is None:
            if ENV.use_cython:
                warnings.warn("Torus: Cython kernel unavailable, falling back to NumPy",
                              RuntimeWarning, stacklevel=3)
            return self._render_numpy(grid, M4inv)
        return evaluate_and_pack_torus(
            *grid.compute_cell_center_ranges(), *self.grid.compute_center_vector(),
            self.R, self.r, M4inv=M4inv)
```

Keep `_render_numpy`: it is the fallback, and what the kernel is tested against.

## Tests

`tests/test_torus.py`. Compare with a number that you know, not only with "something is there":

```python
import numpy as np
import pytest

from voxelcad import Cube
from voxelcad.torus import Torus


def volume(part):
    part.render_volume()
    return part._unpack_volume().sum() * np.prod(part.grid.voxel_size_vector)


@pytest.mark.parametrize("move", [
    lambda t: t, lambda t: t.translate([0, 0, 5]), lambda t: t.rotate_x(30)])
def test_volume(move):
    ring = move(Torus(R=4, r=1.5, voxel_size=0.1))
    assert volume(ring) == pytest.approx(2 * np.pi**2 * 4 * 1.5**2, rel=0.01)


def test_half_of_it():
    half = Torus(R=4, r=1.5, voxel_size=0.1) - Cube(20, voxel_size=0.1).translate([-10, -10, 0])
    assert volume(half) == pytest.approx(np.pi**2 * 4 * 1.5**2, rel=0.01)
```

With a kernel add one that compares it with NumPy, as `tests/test_endian_regression.py` does.

## Checklist

- [ ] `_set_box()`, and no filled voxel outside the box
- [ ] `_render_numpy()` and `_render_cython()`, both with `M4inv`
- [ ] Named in `src/voxelcad/__init__.py`
- [ ] Tests: volume, transformed, in a boolean, kernel against NumPy
- [ ] A section with an example in the [Geometry Catalog](../user/geometry-catalog.md), and `python docs/tools/extract_examples.py && python docs/tools/render_examples.py` for its picture
