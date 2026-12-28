"""What export() returns: the volume in the file beside that of the voxels."""
import warnings

import numpy as np
import pytest
import pyvista as pv

from voxelcad import Cube, ExportReport, GyroidCube, Sphere, ThinWallWarning, VoxelModel
from voxelcad.voxel_grid import VoxelGrid


def volume_in_file(path):
    """Triangles of a binary STL file and the volume they enclose."""
    row = np.dtype([('n', '<f4', 3), ('p', '<f4', (3, 3)), ('a', '<u2')])
    p = np.fromfile(path, dtype=row, offset=84)['p'].astype(float)
    return len(p), np.linalg.det(p).sum() / 6.0


def filled(part):
    return part._unpack_volume().sum() * np.prod(
        part.grid.voxel_size_vector.astype(float))


@pytest.mark.parametrize('options', [
    {}, {'mc_stride': 1}, {'method': 'cdt'}, {'filter_first': False},
    {'isovalue': 0.5}, {'target_reduction': 0.5}, {'cache': False},
    {'only_largest_component': True}, {'exact': True}], ids=str)
def test_it_tells_what_is_in_the_file(tmp_path, options):
    part = Cube(8, voxel_size=0.25) - Sphere(2, voxel_size=0.25).translate(
        [4, 4, 4])
    report = part.export(tmp_path / 'part.stl', **options)
    triangles, volume = volume_in_file(tmp_path / 'part.stl')
    assert report.triangles == triangles
    assert report.mesh_volume == pytest.approx(volume, rel=1e-4)
    assert report.voxel_volume == pytest.approx(filled(part))
    assert report.share == pytest.approx(volume / filled(part), rel=1e-4)


def test_a_wall_that_came_out_thin_shows(tmp_path):
    def lattice():
        return GyroidCube(10, center=True, lattice_param=0.2, thresh1=-0.15,
                          thresh2=0.15, voxel_size=0.25)
    with pytest.warns(ThinWallWarning, match='thin for this sampling'):
        report = lattice().export(tmp_path / 'part.stl')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        fine = lattice().export(tmp_path / 'part.stl', mc_stride=1)
    assert 0.5 < report.share < 0.7
    assert fine.share > 0.9


def test_3mf_has_the_same_report(tmp_path):
    part = Sphere(3, voxel_size=0.25)
    stl, mf = (part.export(tmp_path / f'part.{e}') for e in ('stl', '3mf'))
    assert (mf.triangles, mf.voxel_volume) == (stl.triangles, stl.voxel_volume)
    assert mf.mesh_volume == pytest.approx(stl.mesh_volume, rel=1e-4)


@pytest.mark.parametrize('ending', ['stl', '3mf'])
def test_a_mesh_that_was_given_has_no_share(tmp_path, ending):
    part = Sphere(3, voxel_size=0.25)
    part.pv_surf = pv.Box((0, 2, 0, 3, 0, 4))      # six rectangles
    report = part.export(tmp_path / f'part.{ending}')
    assert report.triangles == 12
    assert report.mesh_volume == pytest.approx(24)
    assert report.voxel_volume is None and report.share is None
    assert '%' not in str(report)


def test_uneven_voxels_and_odd_counts(tmp_path):
    # 5 x 3 x 7 voxels don't fill whole bytes
    grid = VoxelGrid((0, 2.5), (0, 3), (0, 1.75), voxel_size=(0.5, 1.0, 0.25))
    part = VoxelModel(grid, np.ones((5, 3, 7), bool))
    report = part.export(tmp_path / 'part.stl', mc_stride=1)
    assert report.voxel_volume == pytest.approx(5 * 3 * 7 * 0.125)


def test_nothing_drawn_nothing_to_compare(tmp_path):
    ball = Sphere(1, voxel_size=0.25)
    with pytest.warns(UserWarning):
        report = (ball & ball.translate([9, 0, 0])).export(tmp_path / 'p.stl')
    assert (report.triangles, report.mesh_volume, report.share) == (0, 0, None)


def test_it_reads_as_one_line():
    report = ExportReport(12, 5.0, 8.0)
    assert str(report) == repr(report) == (
        "12 triangles enclose 5 cubic units, 62.5% of the filled voxels (8)")
