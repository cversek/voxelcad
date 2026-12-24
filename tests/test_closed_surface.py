"""Exported meshes must be closed, however thin or ragged the solid is.

On a cube face whose solid corners lie on one diagonal the surface can be cut
in two ways.  Two cubes that share such a face must cut it alike, or the mesh
has open edges there.
"""
from collections import Counter

from voxelcad.voxel_model import VoxelModel
from voxelcad.voxel_grid import VoxelGrid
import numpy as np
import pytest
import pyvista as pv

from voxelcad import GyroidCube
from voxelcad._kernels import _mc_tables_lewiner as tables
from voxelcad._kernels._fused_parallel import fused_mesh_export, fused_stl_export
from voxelcad.utils.spectral import compute_butterworth_kernel

KERNEL = compute_butterworth_kernel(order=4, cutoff=0.25, radius=3)['int8']
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4),
         (0, 4), (1, 5), (2, 6), (3, 7)]
FACES = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
         (0, 3, 2, 1), (4, 5, 6, 7)]


def edge_between(a, b):
    return next(e for e, ends in enumerate(EDGES) if set(ends) == {a, b})


def expected_outline(pattern):
    """Where the surface meets the cube's faces when solid corners are joined."""
    lines = set()
    for face in FACES:
        solid = [bool(pattern >> v & 1) for v in face]
        around = [edge_between(face[i], face[(i + 1) % 4]) for i in range(4)]
        cut = [i for i in range(4) if solid[i] != solid[(i + 1) % 4]]
        if len(cut) == 2:
            lines.add(frozenset(around[i] for i in cut))
        elif len(cut) == 4:             # each empty corner is cut off alone
            lines |= {frozenset((around[i - 1], around[i]))
                      for i in range(4) if not solid[i]}
    return lines


@pytest.mark.parametrize('pattern', range(256))
def test_every_pattern_meets_its_neighbours_by_the_same_rule(pattern):
    count, *row = tables.fast_tiling[pattern]
    row = [int(e) for e in row[:count]]
    assert 12 not in row, 'the fused kernels have no center vertex'
    sides = Counter()
    for tri in zip(row[::3], row[1::3], row[2::3]):
        sides.update((tri[i], tri[(i + 1) % 3]) for i in range(3))
    outline = {frozenset(s) for s, n in sides.items() if n != sides[s[::-1]]}
    assert outline == expected_outline(pattern)


def noise(filled):
    """Single random voxels: every kind of contact, many of them diagonal."""
    solid = np.random.default_rng(1).random((40, 33, 27)) < filled
    return np.packbits(solid.ravel(order='F')), solid.shape, (1.0, 1.0, 1.0)


def thin_gyroid(size, voxel_size):
    m = GyroidCube(size, lattice_param=0.5, thresh1=-0.5, thresh2=0.5,
                   center=True, voxel_size=voxel_size)
    m.render_volume()
    return m.voxel_data, m.grid.res_vector, m.grid.voxel_size_vector


def export(path, kernel, packed, res, vs, stride):
    args = (packed, *(int(r) for r in res), KERNEL, *(float(v) for v in vs))
    if kernel == 'stl':
        fused_stl_export(*args, str(path), stride=stride)
        return pv.read(path).clean(tolerance=1e-5 * float(vs[0]), absolute=True)
    verts, faces = fused_mesh_export(*args, stride=stride)[:2]
    return pv.PolyData.from_regular_faces(np.asarray(verts), np.asarray(faces))


@pytest.mark.parametrize('stride', [1, 2])
@pytest.mark.parametrize('kernel', ['stl', 'mesh'])
@pytest.mark.parametrize('solid', [
    noise(0.2), noise(0.35), noise(0.5), noise(0.65),
    thin_gyroid(10.1, 0.3), thin_gyroid(10, 0.4), thin_gyroid(10.1, 0.15),
], ids=['noise20', 'noise35', 'noise50', 'noise65',
        'gyroid_v0.3', 'gyroid_v0.4', 'gyroid_v0.15'])
def test_an_exported_mesh_has_no_open_edges(tmp_path, kernel, solid, stride):
    mesh = export(tmp_path / 'm.stl', kernel, *solid, stride)
    assert mesh.n_cells > 0
    assert mesh.n_open_edges == 0
    assert mesh.volume > 0, 'normals point outward'


def test_walls_that_touch_along_a_diagonal_stay_one_piece(tmp_path):
    mesh = export(tmp_path / 'm.stl', 'stl', *thin_gyroid(10, 0.4), 1)
    assert mesh.split_bodies().n_blocks == 1


#: 37 voxels of a 16^3 grid, x, y and z as hex digits.  Six samples of the
#: filter's reach, three along each axis both ways, are all filled, and what
#: lies between them is not.
BETWEEN_THE_PROBES = """
066 068 266 268 286 288 606 608 660 662 666 668 66c 66e 6c6 6c8 806 808 826 828
860 862 866 868 86c 86e 880 882 886 888 88c 88e 8c6 8c8 8e6 8e8 e66""".split()


def test_a_detail_between_the_probed_samples_leaves_no_hole(tmp_path):
    V = np.zeros((16, 16, 16), dtype=bool)
    for at in BETWEEN_THE_PROBES:
        V[tuple(int(digit, 16) for digit in at)] = True
    part = VoxelModel(grid=VoxelGrid((0, 16), (0, 16), (0, 16), voxel_size=1),
                      voxel_data=V)
    mesh = part.render_surface_mesh(mc_stride=2, filter_first=False,
                                    cache=False)
    part.export(str(tmp_path / 'part.stl'), mc_stride=2, filter_first=False)
    for made in (mesh, pv.read(tmp_path / 'part.stl')):
        corners = np.asarray(made.points)[made.faces.reshape(-1, 4)[:, 1:]]
        assert len(corners) == 8
        _, number = np.unique(corners.reshape(-1, 3), axis=0,
                              return_inverse=True)
        faces = number.reshape(-1, 3)
        edges = np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]],
                                   faces[:, [2, 0]]]), axis=1)
        assert (np.unique(edges, axis=0, return_counts=True)[1] == 2).all()
