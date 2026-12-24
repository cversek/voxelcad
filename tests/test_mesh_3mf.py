"""3MF files, read back by a parser of our own and by others where installed."""
import warnings
import xml.etree.ElementTree as ET
import zipfile
import zlib
from decimal import Decimal

import numpy as np
import pytest
import pyvista as pv

from voxelcad import Cube, GyroidCube, Sphere
from voxelcad import mesh_3mf
from voxelcad.mesh_3mf import save_3mf

CORE = '{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}'
RELS = '{http://schemas.openxmlformats.org/package/2006/relationships}'
TYPES = '{http://schemas.openxmlformats.org/package/2006/content-types}'


def read(path):
    """(unit, [(points, triangles) of each object that is built])"""
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        kinds = {e.get('Extension'): e.get('ContentType')
                 for e in ET.fromstring(z.read('[Content_Types].xml'))
                 if e.tag == TYPES + 'Default'}
        link, = ET.fromstring(z.read('_rels/.rels')).findall(
            RELS + 'Relationship')
        assert link.get('Type') == (
            'http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel')
        part = link.get('Target')
        assert part.startswith('/')
        assert kinds['model'] == (
            'application/vnd.ms-package.3dmanufacturing-3dmodel+xml')
        assert kinds['rels'] == (
            'application/vnd.openxmlformats-package.relationships+xml')
        model = ET.fromstring(z.read(part[1:]))
    assert model.tag == CORE + 'model'
    objects = {o.get('id'): o for o in model.iter(CORE + 'object')}
    built = []
    for item in model.find(CORE + 'build'):
        assert item.get('transform') is None
        mesh = objects.pop(item.get('objectid')).find(CORE + 'mesh')
        built.append((
            np.array([[float(v.get(a)) for a in 'xyz'] for v in
                      mesh.find(CORE + 'vertices')]).reshape(-1, 3),
            np.array([[int(t.get(a)) for a in ('v1', 'v2', 'v3')] for t in
                      mesh.find(CORE + 'triangles')]).reshape(-1, 3)))
    assert not objects, "an object that is not built"
    return model.get('unit'), built


def the_one(path):
    unit, built = read(path)
    assert unit == 'millimeter' and len(built) == 1
    return built[0]


def volume(points, triangles):
    """Positive when the triangles run counterclockwise seen from outside."""
    t = points[triangles] - points.mean(axis=0)
    return np.einsum('ij,ij->', t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6


def closed_and_oriented(triangles):
    runs = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]],
                      triangles[:, [2, 0]]])
    there = {tuple(r) for r in runs.tolist()}
    return len(there) == len(runs) and all((b, a) in there for a, b in there)


@pytest.fixture(scope='module')
def ball():
    return Sphere(3, voxel_size=0.2).render_surface_mesh()


def soup(mesh):
    """The same triangles, each with three points of its own, as in an STL."""
    corners = mesh.points[mesh.faces.reshape(-1, 4)[:, 1:]].reshape(-1, 3)
    n = mesh.n_cells
    return pv.PolyData(corners, np.column_stack(
        [np.full(n, 3), np.arange(3 * n).reshape(-1, 3)]))


def test_a_ball_comes_back_the_same(ball, tmp_path):
    save_3mf(ball, tmp_path / 'ball.3mf')
    points, triangles = the_one(tmp_path / 'ball.3mf')
    assert len(points) == ball.n_points and len(triangles) == ball.n_cells
    assert closed_and_oriented(triangles)
    assert volume(points, triangles) == pytest.approx(ball.volume, rel=1e-5)
    np.testing.assert_allclose(
        np.sort(points, axis=0), np.sort(ball.points, axis=0), atol=1e-6)


def test_triangles_with_points_of_their_own_share_them_in_the_file(
        ball, tmp_path):
    save_3mf(soup(ball), tmp_path / 'soup.3mf')
    points, triangles = the_one(tmp_path / 'soup.3mf')
    assert len(points) == ball.n_points and len(triangles) == ball.n_cells
    assert closed_and_oriented(triangles)


@pytest.mark.parametrize("at", [[1000, -2000, 50], [-3.0, 0.5, 1e5]])
def test_far_from_the_origin(at, tmp_path):
    mesh = Sphere(3, voxel_size=0.2).translate(at).render_surface_mesh()
    save_3mf(mesh, tmp_path / 'far.3mf')
    points, triangles = the_one(tmp_path / 'far.3mf')
    assert closed_and_oriented(triangles)
    # As good as the float32 of the mesh, no worse
    order = np.lexsort(points.T), np.lexsort(np.asarray(mesh.points, float).T)
    worst = np.spacing(np.float32(np.abs(at).max()))
    assert np.abs(points[order[0]] - mesh.points[order[1]]).max() <= worst
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    np.testing.assert_allclose(middle, at, atol=0.02 + 2 * worst)


def test_far_out_along_one_axis_the_others_stay_as_fine(ball, tmp_path):
    save_3mf(ball.translate([20000, 0, 0]), tmp_path / 'far.3mf')
    points, _ = the_one(tmp_path / 'far.3mf')
    np.testing.assert_allclose(points[:, 1:], ball.points[:, 1:], atol=1e-7)


@pytest.mark.parametrize("size", [1e-4, 1e4])
def test_a_tiny_part_and_a_huge_one_keep_their_shape(ball, size, tmp_path):
    mesh = ball.scale(size)
    save_3mf(mesh, tmp_path / 'part.3mf')
    points, triangles = the_one(tmp_path / 'part.3mf')
    assert len(points) == ball.n_points and closed_and_oriented(triangles)
    assert volume(points, triangles) == pytest.approx(
        ball.volume * size ** 3, rel=1e-4)


def test_a_closed_mesh_that_merging_would_open_is_left_as_it_is(tmp_path):
    """Points 0 and 1 are one place: merged, four triangles meet at 0-2."""
    points = np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1]])
    faces = [[0, 1, 3], [1, 2, 3], [2, 0, 3], [1, 0, 4], [2, 1, 4], [0, 2, 4]]
    mesh = pv.PolyData(points.astype('float32'),
                       np.column_stack([np.full(6, 3), faces]))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        save_3mf(mesh, tmp_path / 'p.3mf')
    assert the_one(tmp_path / 'p.3mf')[1].tolist() == faces


@pytest.mark.parametrize("at", [[0, 0, 0], [20000, 0, 0]])
def test_triangles_without_width_are_left_out(at, tmp_path):
    mesh = part().translate(at).render_surface_mesh(method='cdt')
    distinct = len(np.unique(mesh.points, axis=0))
    assert distinct < mesh.n_points, "this mesh no longer has any"
    save_3mf(mesh, tmp_path / 'p.3mf')
    points, triangles = the_one(tmp_path / 'p.3mf')
    assert len(points) == distinct and closed_and_oriented(triangles)
    # Not mesh.volume: in float32, it is off by 1e-4 this far out
    assert volume(points, triangles) == pytest.approx(volume(np.asarray(
        mesh.points, float), mesh.faces.reshape(-1, 4)[:, 1:]), rel=1e-6)


def test_the_text_is_packed_at_the_quick_level(ball, tmp_path):
    """A ZipInfo of its own would bring level 6, three times as slow."""
    save_3mf(ball, tmp_path / 'a.3mf')
    with zipfile.ZipFile(tmp_path / 'a.3mf') as z:
        found = z.getinfo('3D/3dmodel.model')
        text = z.read(found)
    quick = zlib.compressobj(1, zlib.DEFLATED, -15)
    assert found.compress_size == pytest.approx(
        len(quick.compress(text) + quick.flush()), rel=0.01)


def test_pieces_and_cavities_are_one_object(tmp_path):
    """In objects of their own a cavity would be a solid, and a slicer may
    set each piece down on the plate."""
    part = (Sphere(3, voxel_size=0.2) - Sphere(2, voxel_size=0.2)
            | Cube(1, voxel_size=0.2).translate([5, 0, 0]))
    mesh = part.render_surface_mesh()
    save_3mf(mesh, tmp_path / 'part.3mf')
    points, triangles = the_one(tmp_path / 'part.3mf')
    assert closed_and_oriented(triangles)
    assert volume(points, triangles) == pytest.approx(mesh.volume, rel=1e-4)
    assert volume(points, triangles) < 0.8 * 4 / 3 * np.pi * 27


@pytest.mark.parametrize("places", [0, 1, 4, 7, 12])
def test_numbers_are_written_as_python_writes_them(places):
    values = np.array([0, -0.0, 1, -1, 0.5, 9.99999996, -9.99999996, 10, 99.95,
                       0.049, -0.0499, 123456.789, -100000, 1e-9, -1e-9, 7e-5])
    buffer = mesh_3mf._rows([b'<', b'>\n'],
                            [mesh_3mf._decimals(values, places)])
    wanted = [f"{Decimal(int(np.rint(v * 10.0 ** places))).scaleb(-places):f}"
              for v in values]
    assert buffer.decode().split() == [f"<{w}>" for w in wanted]


def test_whole_numbers_of_every_length():
    values = np.array([0, 1, 9, 10, 99, 100, 9999, 10000, 10001, 99999999,
                       100000000, 2 ** 31 - 1, 2 ** 40])
    text = mesh_3mf._rows([b'"', b'"\n'], [mesh_3mf._decimals(values, 0)])
    assert text.decode().split() == [f'"{v}"' for v in values]


def test_many_blocks_give_the_same_file_as_one(ball, tmp_path, monkeypatch):
    save_3mf(ball, tmp_path / 'one.3mf')
    monkeypatch.setattr(mesh_3mf, 'ROWS', 7)
    save_3mf(ball, tmp_path / 'many.3mf')
    one, many = (zipfile.ZipFile(tmp_path / f'{n}.3mf').read('3D/3dmodel.model')
                 for n in ('one', 'many'))
    assert one == many


def test_the_same_part_gives_the_same_bytes(ball, tmp_path):
    save_3mf(ball, tmp_path / 'a.3mf')
    save_3mf(ball.copy(), tmp_path / 'b.3mf')
    assert (tmp_path / 'a.3mf').read_bytes() == (tmp_path / 'b.3mf').read_bytes()


def test_the_mesh_is_left_as_it_was(ball, tmp_path):
    before = ball.points.copy(), ball.faces.copy()
    save_3mf(ball, tmp_path / 'a.3mf')
    np.testing.assert_array_equal(ball.points, before[0])
    np.testing.assert_array_equal(ball.faces, before[1])


def test_an_open_mesh_is_written_and_said(ball, tmp_path):
    faces = ball.faces.reshape(-1, 4)[1:]
    with pytest.warns(UserWarning, match='not closed.*3 open'):
        save_3mf(pv.PolyData(ball.points, faces), tmp_path / 'open.3mf')
    assert len(the_one(tmp_path / 'open.3mf')[1]) == ball.n_cells - 1


def test_a_closed_mesh_gives_no_warning(ball, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        save_3mf(ball, tmp_path / 'a.3mf')


def test_a_mesh_without_triangles_is_a_valid_file(tmp_path):
    """The format has no object without triangles."""
    save_3mf(pv.PolyData(), tmp_path / 'none.3mf')
    assert read(tmp_path / 'none.3mf') == ('millimeter', [])


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_a_point_that_is_nowhere_is_refused_and_no_file_is_left(
        ball, bad, tmp_path):
    mesh = ball.copy()
    mesh.points[5, 1] = bad
    with pytest.raises(ValueError, match='finite'):
        save_3mf(mesh, tmp_path / 'bad.3mf')
    assert not (tmp_path / 'bad.3mf').exists()


# --- export ---------------------------------------------------------------

def part():
    return GyroidCube(4, lattice_param=0.3, thresh1=-0.5, thresh2=0.5,
                      voxel_size=0.1)


@pytest.mark.parametrize("options", [
    {}, {'mc_stride': 1}, {'method': 'cdt'}, {'isovalue': -0.1},
    {'target_reduction': 0.5}, {'only_largest_component': True},
    {'filter_first': True}, {'lowpass_cutoff': 0.4, 'lowpass_order': 2},
    {'compute_normals': False, 'cache': False}], ids=str)
def test_export_takes_the_options_of_stl(options, tmp_path):
    part().export(str(tmp_path / 'p.stl'), **options)
    part().export(str(tmp_path / 'p.3mf'), **options)
    stl = pv.read(tmp_path / 'p.stl')
    points, triangles = the_one(tmp_path / 'p.3mf')
    assert closed_and_oriented(triangles)
    assert len(triangles) == pytest.approx(stl.n_cells, rel=0.002)
    corners = np.asarray(stl.points, float)[stl.faces.reshape(-1, 4)[:, 1:]]
    assert volume(points, triangles) == pytest.approx(volume(
        corners.reshape(-1, 3), np.arange(len(corners) * 3).reshape(-1, 3)),
        rel=1e-4)


def test_an_option_nobody_knows_is_refused(tmp_path):
    with pytest.raises(TypeError, match='mc_strid'):
        part().export(str(tmp_path / 'p.3mf'), mc_strid=1)


def test_an_empty_part_is_said_and_written(tmp_path):
    empty = Cube(1, voxel_size=0.1) - Cube(1, voxel_size=0.1)
    with pytest.warns(UserWarning, match='empty'):
        empty.export(str(tmp_path / 'empty.3mf'))
    assert read(tmp_path / 'empty.3mf')[1] == []


def test_a_file_name_beyond_ascii(tmp_path):
    name = tmp_path / 'Käfig für Ø5 – 格子.3mf'
    Sphere(1, voxel_size=0.1).export(str(name), mc_stride=1)
    assert closed_and_oriented(the_one(name)[1])


# --- other readers --------------------------------------------------------

def test_the_reference_library_reads_it_without_a_warning(tmp_path):
    lib3mf = pytest.importorskip('lib3mf')
    mesh = part().render_surface_mesh()
    save_3mf(mesh, tmp_path / 'p.3mf')
    model = lib3mf.get_wrapper().CreateModel()
    reader = model.QueryReader('3mf')
    reader.SetStrictModeActive(True)
    reader.ReadFromFile(str(tmp_path / 'p.3mf'))
    assert reader.GetWarningCount() == 0
    assert model.GetUnit() == lib3mf.ModelUnit.MilliMeter
    objects = model.GetMeshObjects()
    assert objects.Count() == 1 and objects.MoveNext()
    found = objects.GetCurrentMeshObject()
    assert found.IsManifoldAndOriented() and found.IsValid()
    assert found.GetVertexCount() == mesh.n_points
    assert found.GetTriangleCount() == mesh.n_cells


def test_trimesh_reads_the_same_part(tmp_path):
    trimesh = pytest.importorskip('trimesh')
    pytest.importorskip('networkx')
    pytest.importorskip('lxml')
    mesh = part().render_surface_mesh()
    save_3mf(mesh, tmp_path / 'p.3mf')
    scene = trimesh.load_scene(str(tmp_path / 'p.3mf'))
    found = scene.to_geometry()
    assert scene.units == 'millimeter'
    assert found.is_watertight and found.is_winding_consistent
    assert found.volume == pytest.approx(mesh.volume, rel=1e-4)
