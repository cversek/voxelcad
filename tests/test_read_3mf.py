"""3MF files read: our own, other programs', and what the format allows."""
import zipfile

import numpy as np
import pytest

from voxelcad import Cube, GyroidCube, Sphere
from voxelcad.mesh_3mf import _CONTENT_TYPES, _RELATIONSHIPS, read_3mf, save_3mf
from voxelcad.voxel_model import VoxelModel

CORE = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
#: A tetrahedron of volume 1/6, its attributes not in the usual order
TETRA = ('<mesh><vertices><vertex y="0" x="0" z="0"/><vertex x="1" y="0" '
         'z="0"/><vertex x="0" y="1e0" z="0"/><vertex z="1" x="0" y="0"/>'
         '</vertices><triangles><triangle v3="1" v1="0" v2="2" pid="7"/>'
         '<triangle v1="0" v2="1" v3="3"/><triangle v1="1" v2="2" v3="3"/>'
         '<triangle v1="0" v2="3" v3="2"/></triangles></mesh>')


def write(path, resources, build, unit='unit="millimeter"',
          relationships=_RELATIONSHIPS, part='3D/3dmodel.model'):
    with zipfile.ZipFile(path, 'w') as z:
        z.writestr('[Content_Types].xml', _CONTENT_TYPES)
        z.writestr('_rels/.rels', relationships)
        z.writestr(part, f'<?xml version="1.0"?><model {unit} xmlns="{CORE}">'
                         f'<resources>{resources}</resources><build>{build}'
                         f'</build></model>')
    return path


def solid(i=1):
    return f'<object id="{i}" type="model">{TETRA}</object>'


def test_our_own_file_comes_back(tmp_path):
    mesh = GyroidCube(4, lattice_param=0.3, thresh1=-0.5, thresh2=0.5,
                      voxel_size=0.1).render_surface_mesh()
    save_3mf(mesh, tmp_path / 'p.3mf')
    back = read_3mf(tmp_path / 'p.3mf')
    np.testing.assert_allclose(back.points, mesh.points, atol=1e-6)
    np.testing.assert_array_equal(back.faces, mesh.faces)


@pytest.mark.parametrize("unit,mm", [
    ('', 1), ('unit="micron"', 1e-3), ('unit="centimeter"', 10),
    ('unit="inch"', 25.4), ('unit="foot"', 304.8), ('unit="meter"', 1000)])
def test_units_become_millimetres(unit, mm, tmp_path):
    mesh = read_3mf(write(tmp_path / 'p.3mf', solid(),
                          '<item objectid="1"/>', unit))
    np.testing.assert_allclose(mesh.bounds, (0, mm) * 3, rtol=1e-6)


def test_only_what_is_built_and_as_often_as_it_is(tmp_path):
    mesh = read_3mf(write(
        tmp_path / 'p.3mf', solid(1) + solid(2),
        '<item objectid="1"/>'
        '<item objectid="1" transform="1 0 0 0 1 0 0 0 1 5 6 7"/>'))
    assert mesh.n_cells == 8
    np.testing.assert_allclose(mesh.bounds, (0, 6, 0, 7, 0, 8))
    assert mesh.volume == pytest.approx(2 / 6, rel=1e-5)


def test_a_turn_goes_the_way_the_format_says(tmp_path):
    """Points are rows: x' = x m00 + y m10 + z m20 + m30."""
    mesh = read_3mf(write(
        tmp_path / 'p.3mf', solid(),
        '<item objectid="1" transform="0 2 0 -1 0 0 0 0 1 0 0 0"/>'))
    np.testing.assert_allclose(mesh.points[1], (0, 2, 0))
    np.testing.assert_allclose(mesh.points[2], (-1, 0, 0))


def test_components_are_put_together_and_moved_in_turn(tmp_path):
    parts = ('<object id="3" type="model"><components>'
             '<component objectid="1"/>'
             '<component objectid="1" transform="1 0 0 0 1 0 0 0 1 10 0 0"/>'
             '</components></object>')
    mesh = read_3mf(write(
        tmp_path / 'p.3mf', solid(1) + parts,
        '<item objectid="3" transform="2 0 0 0 2 0 0 0 2 0 0 1"/>'))
    np.testing.assert_allclose(mesh.bounds, (0, 22, 0, 2, 1, 3))


def test_a_mirrored_part_is_not_inside_out(tmp_path):
    def signed(mesh):
        t = np.asarray(mesh.points, float)[mesh.faces.reshape(-1, 4)[:, 1:]]
        return np.einsum('ij,ij->', t[:, 0], np.cross(t[:, 1], t[:, 2])) / 6
    mesh = read_3mf(write(
        tmp_path / 'p.3mf', solid(),
        '<item objectid="1"/>'
        '<item objectid="1" transform="-1 0 0 0 1 0 0 0 1 9 0 0"/>'))
    assert signed(mesh) == pytest.approx(2 / 6)


def test_the_model_is_found_by_the_package_and_not_by_its_name(tmp_path):
    path = write(tmp_path / 'p.3mf', solid(), '<item objectid="1"/>',
                 relationships=_RELATIONSHIPS.replace(
                     '/3D/3dmodel.model', 'other/part.model'),
                 part='other/part.model')
    assert read_3mf(path).n_cells == 4


def test_nothing_built_is_an_empty_mesh(tmp_path):
    assert read_3mf(write(tmp_path / 'p.3mf', solid(), '')).n_cells == 0


@pytest.mark.parametrize("resources,build,said", [
    (solid(), '<item objectid="8"/>', "object 8"),
    ('<object id="1"><components><component objectid="1"/></components>'
     '</object>', '<item objectid="1"/>', "itself"),
    (solid().replace('v2="2" pid', 'v2="9" pid'), '<item objectid="1"/>',
     "point 9")])
def test_a_broken_file_is_refused(resources, build, said, tmp_path):
    with pytest.raises(ValueError, match=said):
        read_3mf(write(tmp_path / 'p.3mf', resources, build))


def test_a_zip_that_is_no_3mf_is_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / 'p.3mf', 'w') as z:
        z.writestr('a.txt', 'a')
    with pytest.raises(ValueError, match='not a 3MF'):
        read_3mf(tmp_path / 'p.3mf')


def test_there_and_back_by_way_of_the_file(tmp_path):
    part = (Sphere(3, voxel_size=0.1) - Sphere(2, voxel_size=0.1)
            | Cube(1, voxel_size=0.1).translate([5, 0, 0]))
    part.export(str(tmp_path / 'p.3mf'), mc_stride=1)
    back = VoxelModel.from_mesh(tmp_path / 'p.3mf', voxel_size=0.1)
    volumes = [m._unpack_volume().sum() * np.prod(m.grid.voxel_size_vector)
               for m in (part, back)]
    assert volumes[1] == pytest.approx(volumes[0], rel=0.01)


def test_a_file_of_the_reference_library(tmp_path):
    lib3mf = pytest.importorskip('lib3mf')
    mesh = Sphere(2, voxel_size=0.2).render_surface_mesh()
    model = lib3mf.get_wrapper().CreateModel()
    model.SetUnit(lib3mf.ModelUnit.CentiMeter)
    thing = model.AddMeshObject()
    points, faces = [], []
    for p in mesh.points.tolist():
        v = lib3mf.Position()
        v.Coordinates[:] = p
        points.append(v)
    for f in mesh.faces.reshape(-1, 4)[:, 1:].tolist():
        t = lib3mf.Triangle()
        t.Indices[:] = f
        faces.append(t)
    thing.SetGeometry(points, faces)
    model.AddBuildItem(thing, lib3mf.get_wrapper().GetTranslationTransform(
        1, 0, 0))
    model.QueryWriter('3mf').WriteToFile(str(tmp_path / 'p.3mf'))
    back = read_3mf(tmp_path / 'p.3mf')
    assert back.n_cells == mesh.n_cells
    assert back.volume == pytest.approx(1000 * mesh.volume, rel=1e-3)
    assert back.center[0] == pytest.approx(10, abs=0.01)


def test_a_part_in_another_file_is_not_taken_for_one_here(tmp_path):
    """The number of an object is its own in its file only: a cube of 1 mm that
    nothing used came out in place of the part."""
    pv = pytest.importorskip('pyvista')
    from voxelcad.mesh_3mf import read_3mf, save_3mf
    name = tmp_path / 'p.3mf'
    save_3mf(pv.Cube().triangulate(), name)
    with zipfile.ZipFile(name) as z:
        files = {n: z.read(n) for n in z.namelist()}
    main = next(n for n in files if n.endswith('.model'))
    text = files[main].decode()
    text = text.replace('<model ', '<model xmlns:p="http://schemas.microsoft'
                        '.com/3dmanufacturing/production/2015/06" ', 1)
    text = text.replace('</resources>', (
        '<object id="2" type="model"><components><component objectid="1" '
        'p:path="/3D/other.model"/></components></object></resources>'))
    text = text.replace('<item objectid="1"/>', '<item objectid="2"/>')
    files[main] = text.encode()
    with zipfile.ZipFile(name, 'w') as z:
        for n, content in files.items():
            z.writestr(n, content)
    with pytest.raises(ValueError, match='object 1 of /3D/other.model'):
        read_3mf(name)
