# Storage Format

`part.voxel_data` is a flat array of `uint8` with one bit for each voxel: 128 MB for 1024^3 voxels. `part._voxel_shape` is `(rx, ry, rz)`.

## Order

x runs fastest, then y, then z, and the first voxel of a byte is its highest bit:

```
lin_idx  = i + j * rx + k * rx * ry
byte_idx = lin_idx >> 3
bit      = 7 - (lin_idx & 7)
```

In NumPy that is Fortran order and the default bit order of `packbits`:

```python
packed = np.packbits(V.ravel(order='F'))
V = np.unpackbits(packed)[:rx*ry*rz].reshape((rx, ry, rz), order='F').view(bool)
```

`[:rx*ry*rz]` cuts off the bits that fill the last byte. NumPy's own order, C, scrambles the part without an error.

**Why x first.** The kernels go through the grid slice by slice in z, in parallel. In this order a slice is one stretch of memory, so each thread writes its own bytes, and one slice can be read without the rest.

**Rows don't start at a byte.** With 34 voxels in x the second row begins in the middle of the fifth byte. Slices too share a byte, unless `rx * ry` is a multiple of eight, so the threads of a kernel take [several slices at a time](memory-model.md#threads). A boolean adds up to seven columns while it renders, so that rows are whole bytes too (`VoxelGrid.widened()`).

## Reading and Writing

| | |
|---|---|
| `VoxelModel(grid=..., voxel_data=V)` | Packs a boolean array. Refuses one that is not boolean or does not fit the grid |
| `part._unpack_volume()` | All voxels as a boolean array `[x, y, z]` |
| `part._unpack_slice(k)` | One slice, `[x, y]`, without unpacking the rest |

Don't count bytes for voxels: `voxel_data.sum()` adds up byte values. Count with `_unpack_volume().sum()`.

## The Grid

`part.grid` is a `VoxelGrid`: the limits `xlim`, `ylim`, `zlim` and the number of voxels `res_vector`. It keeps two sizes:

| | |
|---|---|
| `voxel_size` | What was asked for. A grid that is derived from another one starts from this |
| `voxel_size_vector` | The real size, `extent / res_vector`: smaller where the extent is not a whole number of voxels |

The grid of a shape is one voxel larger than the shape on each side. A grid can be a block of a larger one; it then takes the places of its voxels from that, number by number, so that no voxel flips by rounding.

## Indices

Kernels use `long long` for `lin_idx` and all that is made from it. 32 bits overflow above 1290^3 voxels.
