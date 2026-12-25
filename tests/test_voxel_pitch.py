"""Parts whose size is not a whole number of voxels must keep their size.

The grid spans the part exactly, so its cells are a little smaller than the
requested voxel_size.  Voxels were evaluated at that real pitch, but meshes
were drawn at the requested one, which put the far faces up to a voxel out.
"""
import numpy as np
import pytest
import pyvista as pv

import voxelcad.environment as ENV
from voxelcad import Cube, Sphere, GyroidCube, VoxelModel
from voxelcad.voxel_grid import VoxelGrid

BOX = np.array([6.1, 8.3, 11.45])
CENTER = np.array([20.03, -7.0, 3.3])


@pytest.fixture(params=[True, False], ids=['cython', 'numpy'], autouse=True)
def dispatch(request, monkeypatch):
    """Every test here runs through both evaluation paths."""
    if request.param and not ENV.use_cython:
        pytest.skip("Cython kernels not compiled")
    monkeypatch.setattr(ENV, 'use_cython', request.param)


def export(model, tmp_path, **kw):
    fname = str(tmp_path / "part.stl")
    model.export(fname, mc_stride=1, **kw)
    mesh = pv.read(fname)
    b = np.array(mesh.bounds)
    return mesh, b[0::2], b[1::2]


@pytest.mark.parametrize("method", ['auto', 'cdt'])
@pytest.mark.parametrize("size,vs", [(10.1, 0.25), (10, 0.3), (10, 0.7),
                                     (10, 0.25)])
def test_cube_faces_and_volume(size, vs, method, tmp_path):
    mesh, lo, hi = export(Cube(size, center=True, voxel_size=vs), tmp_path,
                          method=method)
    assert np.all(np.abs(lo + size / 2) <= 0.16 * vs), lo
    assert np.all(np.abs(hi - size / 2) <= 0.16 * vs), hi
    assert mesh.volume == pytest.approx(size ** 3, rel=0.01)


def test_off_centre_box(tmp_path):
    m = Cube(BOX, center=True, voxel_size=0.3).translate(CENTER)
    mesh, lo, hi = export(m, tmp_path)
    assert np.all(np.abs(lo - (CENTER - BOX / 2)) <= 0.05), lo
    assert np.all(np.abs(hi - (CENTER + BOX / 2)) <= 0.05), hi
    assert mesh.volume == pytest.approx(BOX.prod(), rel=0.005)


def test_sphere(tmp_path):
    mesh, lo, hi = export(Sphere(5.05, voxel_size=0.3), tmp_path)
    assert np.all(np.abs(lo + 5.05) <= 0.05), lo
    assert np.all(np.abs(hi - 5.05) <= 0.05), hi
    assert mesh.volume == pytest.approx(4 / 3 * np.pi * 5.05 ** 3, rel=0.01)


def test_rotated_box(tmp_path):
    """Mean position of each face, measured in the frame of the part."""
    shift, deg = np.array([4.0, 0.0, 0.0]), 30
    m = (Cube(BOX, center=True, voxel_size=0.3).translate(shift)
         .rotate_z(deg))
    mesh, _, _ = export(m, tmp_path)
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    pts = mesh.points @ R - shift
    for axis in range(3):
        others = [i for i in range(3) if i != axis]
        core = np.all(np.abs(pts[:, others]) < 0.35 * BOX[others], axis=1)
        for side in (-1, 1):
            face = pts[core & (side * pts[:, axis] > 0), axis].mean()
            assert abs(face - side * BOX[axis] / 2) <= 0.05, (axis, side)
    assert mesh.volume == pytest.approx(BOX.prod(), rel=0.01)


def test_csg_difference_of_different_sizes(tmp_path):
    """The operands share one grid that fits neither exactly, so a face may
    be half a voxel off, but not more."""
    vs = 0.3
    body, hole = np.array([12.1, 9.3, 8.2]), np.array([4.45, 3.1, 20.2])
    m = (Cube(body, center=True, voxel_size=vs)
         - Cube(hole, center=True, voxel_size=vs).translate([2, 0, 0]))
    mesh, lo, hi = export(m, tmp_path)
    tol = (0.5 + 0.12) * vs
    assert np.all(np.abs(lo + body / 2) <= tol), lo
    assert np.all(np.abs(hi - body / 2) <= tol), hi
    p = mesh.points
    wall = p[(np.abs(p[:, 2]) < 2) & (np.abs(p[:, 1]) < 1)
             & (np.abs(p[:, 0]) < 5), 0]
    assert abs(wall.min() - (2 - hole[0] / 2)) <= tol
    assert abs(wall.max() - (2 + hole[0] / 2)) <= tol


def test_gyroid_walls_lie_on_the_analytic_surface(tmp_path):
    size, k, t = 10.1, 0.5 * np.pi, 0.5
    m = GyroidCube(size, lattice_param=0.5, thresh1=-t, thresh2=t,
                   center=True, voxel_size=0.15)
    mesh, lo, hi = export(m, tmp_path)
    assert np.all(np.abs(lo + size / 2) <= 0.05), lo
    assert np.all(np.abs(hi - size / 2) <= 0.05), hi
    p = mesh.points[np.all(np.abs(mesh.points) < 4.6, axis=1)]
    far = p[np.all(p > 2, axis=1)]      # where a wrong pitch adds up
    (cx, cy, cz), (sx, sy, sz) = np.cos(k * far.T), np.sin(k * far.T)
    F = cx * sy + cy * sz + cz * sx
    grad = k * np.array([cz * cx - sx * sy, cx * cy - sy * sz,
                         cy * cz - sz * sx])
    dist = (np.abs(F) - t) / np.linalg.norm(grad, axis=0)
    assert np.sqrt(np.mean(dist ** 2)) <= 0.035


@pytest.mark.parametrize("vs", [(0.3, 0.25, 0.2), (0.7, 0.3, 0.25)])
def test_non_uniform_voxel_size(vs, tmp_path):
    vs = np.array(vs)
    _, lo, hi = export(Cube(10, center=True, voxel_size=vs), tmp_path)
    tol = 0.62 * vs         # the one-voxel margin fits only the first axis
    tol[0] = 0.16 * vs[0]
    assert np.all(np.abs(lo + 5) <= tol), lo
    assert np.all(np.abs(hi - 5) <= tol), hi


def test_same_grid_byte_operation(tmp_path):
    a = Cube(10.1, center=True, voxel_size=0.25)
    b = Cube(10.1, center=True, voxel_size=0.25)
    a.render_volume()
    b.render_volume()
    assert a.grid.same_grid(b.grid)
    _, lo, hi = export(a | b, tmp_path)
    assert np.all(np.abs(lo + 5.05) <= 0.04), lo
    assert np.all(np.abs(hi - 5.05) <= 0.04), hi


def test_resampled_volume_keeps_its_place(tmp_path):
    """A data-only model has no geometry to evaluate: it is resampled."""
    src = Cube(10.1, center=True, voxel_size=0.25)
    src.render_volume()
    data = VoxelModel(grid=src.grid, voxel_data=src._unpack_volume())
    _, lo, hi = export(data.translate([3, 0, 0]), tmp_path)
    assert np.all(np.abs(lo - [-2.05, -5.05, -5.05]) <= 0.04), lo
    assert np.all(np.abs(hi - [8.05, 5.05, 5.05]) <= 0.04), hi


def test_cells_fill_the_grid():
    g = VoxelGrid((0, 10.1), (-3, 4), (0, 5.05), voxel_size=(0.25, 0.3, 0.7))
    assert np.allclose(g.voxel_size_vector * g.res_vector, [10.1, 7, 5.05])
    assert np.all(g.voxel_size_vector <= np.float32([0.25, 0.3, 0.7]))
    for c, lim in zip(g.compute_cell_center_ranges(),
                      (g.xlim, g.ylim, g.zlim)):
        half = (c[1] - c[0]) / 2
        assert np.allclose([c[0] - half, c[-1] + half], lim)
    assert np.allclose(g.voxel_size, [0.25, 0.3, 0.7])


def test_requested_size_survives_operations():
    """Derived grids start from the requested size, not from the slightly
    smaller pitch, or the grid would refine itself at every step."""
    u = Cube(10.1, center=True, voxel_size=0.7)
    for i in range(1, 30):
        u = u | Cube(10.1, center=True, voxel_size=0.7).translate(
            [0.45 * i, 0, 0])
    assert np.allclose(u.grid.voxel_size, 0.7)
    r = Cube(10.1, voxel_size=0.7).rotate_z(20).rotate_x(35).translate(
        [1, 2, 3]).scale(1.5)
    assert np.allclose(r.grid.voxel_size, 0.7)
    a = Cube(10.1, voxel_size=0.7)
    assert a.grid.compatible_grid(Sphere(3, voxel_size=0.7).grid)
    for one in (a.rotate_z(20), a.scale(1.5), a.translate([1, 2, 3])):
        assert np.allclose(one.grid.voxel_size, 0.7, atol=1e-5)


@pytest.mark.parametrize("vs", [0.05, 0.1, 0.25, 0.3, 0.35, 0.4, 0.7, 0.9, 1/3])
def test_a_whole_number_of_voxels_gets_no_extra_one(vs):
    """vs is kept as float32, so n * vs / vs can lie a little above n."""
    for n in (1, 2, 3, 7, 12, 100, 1023, 4096):
        g = VoxelGrid((5, 5 + n * vs), (0, n * vs), (-n * vs, 0), voxel_size=vs)
        assert g.res_vector.tolist() == [n, n, n]
        more = VoxelGrid((0, (n + 0.01) * vs), (0, n * vs), (0, n * vs), voxel_size=vs)
        assert more.res_vector.tolist() == [n + 1, n, n], "a real rest still gets its voxel"


def test_a_part_much_smaller_than_a_voxel_has_one():
    assert VoxelGrid((0, 1e-9), (0, 1), (0, 1), voxel_size=1).res_vector.tolist() == [1, 1, 1]
