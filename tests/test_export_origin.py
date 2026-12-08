"""STL export must be written in world coordinates, not grid-local ones.

A part whose grid starts at (10, 20, 30) used to export near (0, 0, 0)
because neither the fused kernel nor the render_surface_mesh path added
the grid origin.
"""
import struct

import numpy as np
import pytest

from voxelcad import Sphere, Cube

VS = 10.0 / 32
SHIFT = np.array([10.0, 20.0, 30.0])

# (label, export kwargs): fused default, fused strides, CDT-fused, and the
# fallback (render_surface_mesh) variants.
EXPORT_PATHS = [
    ("fused_default", {}),
    ("fused_stride1", {"mc_stride": 1}),
    ("fused_stride2", {"mc_stride": 2}),
    ("cdt_stride1", {"method": "cdt", "mc_stride": 1}),
    ("cdt_stride2", {"method": "cdt", "mc_stride": 2}),
    ("fallback_largest", {"only_largest_component": True}),
    ("fallback_largest_stride1",
     {"only_largest_component": True, "mc_stride": 1}),
]

_TRI = np.dtype([('n', '<f4', 3), ('v', '<f4', (3, 3)), ('a', '<u2')])


def read_binary_stl(path):
    """Return the (3*ntri, 3) vertex array of a binary STL."""
    with open(path, 'rb') as f:
        data = f.read()
    n = struct.unpack('<I', data[80:84])[0]
    tris = np.frombuffer(data[84:84 + 50 * n], dtype=_TRI)
    return tris['v'].reshape(-1, 3).astype(np.float64)


# The mesh kernels carry a separate, pre-existing sub-grid alignment offset
# (half a voxel at stride 1, growing with mc_stride; CDT paths differ by
# about a voxel more).  It is not part of this fix, so the tolerances below
# are positional: a few strided voxels, versus the 10..30 mm (30..90 voxel)
# error of an unapplied grid origin.
def pos_tol(stride):
    return 2.5 * stride * VS


def bbox(v):
    return v.min(axis=0), v.max(axis=0)


def _models():
    return {
        "sphere": (lambda: Sphere(r=5, voxel_size=VS).translate(SHIFT),
                   SHIFT - 5.0, SHIFT + 5.0),
        "cube": (lambda: Cube(size=8, voxel_size=VS, center=True)
                 .translate(SHIFT),
                 SHIFT - 4.0, SHIFT + 4.0),
    }


MODELS = _models()


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("label,kw", EXPORT_PATHS,
                         ids=[p[0] for p in EXPORT_PATHS])
def test_stl_bbox_in_world_coordinates(name, label, kw, tmp_path):
    make, lo, hi = MODELS[name]
    m = make()
    fname = str(tmp_path / "o.stl")
    m.export(fname, **kw)
    vmin, vmax = bbox(read_binary_stl(fname))
    tol = pos_tol(kw.get("mc_stride", 2))  # export() defaults to stride 2
    assert np.all(np.abs(vmin - lo) <= tol), (label, vmin, lo)
    assert np.all(np.abs(vmax - hi) <= tol), (label, vmax, hi)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_paths_agree_with_each_other(name, tmp_path):
    make, _, _ = MODELS[name]
    boxes = []
    for label, kw in EXPORT_PATHS:
        m = make()
        fname = str(tmp_path / f"{label}.stl")
        m.export(fname, **kw)
        boxes.append((label,) + bbox(read_binary_stl(fname)))
    ref_label, rmin, rmax = boxes[0]
    for label, vmin, vmax in boxes[1:]:
        assert np.all(np.abs(vmin - rmin) <= 6 * VS), (label, vmin, rmin)
        assert np.all(np.abs(vmax - rmax) <= 6 * VS), (label, vmax, rmax)


@pytest.mark.parametrize("kw", [{}, {"mc_stride": 1}, {"mc_stride": 2},
                                {"method": "cdt"}],
                         ids=["default", "s1", "s2", "cdt"])
def test_render_surface_mesh_world_coordinates(kw):
    m = Sphere(r=5, voxel_size=VS).translate(SHIFT)
    b = np.array(m.render_surface_mesh(cache=False, **kw).bounds)
    lo, hi = b[0::2], b[1::2]
    tol = pos_tol(kw.get("mc_stride", 1))  # render_surface_mesh default 1
    assert np.all(np.abs(lo - (SHIFT - 5.0)) <= tol), (lo,)
    assert np.all(np.abs(hi - (SHIFT + 5.0)) <= tol), (hi,)


def test_origin_independent_shape(tmp_path):
    """Translating the part moves the mesh by exactly the translation."""
    f0 = str(tmp_path / "a.stl")
    f1 = str(tmp_path / "b.stl")
    Sphere(r=5, voxel_size=VS).export(f0)
    Sphere(r=5, voxel_size=VS).translate(SHIFT).export(f1)
    lo0, hi0 = bbox(read_binary_stl(f0))
    lo1, hi1 = bbox(read_binary_stl(f1))
    assert np.allclose(lo1 - lo0, SHIFT, atol=VS)
    assert np.allclose(hi1 - hi0, SHIFT, atol=VS)


def test_the_package_declares_its_export_frame():
    import voxelcad
    assert voxelcad.EXPORT_FRAME == "world"
