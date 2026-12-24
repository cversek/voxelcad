"""An export that fails leaves what was there, and nothing else."""
import contextlib
import errno
import os
import stat

import pytest

from voxelcad import Sphere
from voxelcad.mesh_3mf import save_3mf
from voxelcad.mesh_repair import save_stl
from voxelcad.whole_file import whole_file

pytest.importorskip("pyvista")

EXPORTS = [('part.stl', {}), ('part.stl', {'method': 'cdt'}),
           ('part.stl', {'filter_first': False}),
           ('part.stl', {'exact': True}),
           ('part.stl', {'target_reduction': 0.5}), ('part.3mf', {})]


@contextlib.contextmanager
def files_up_to(n_bytes):
    """What a full disk does, without one: no file can grow further."""
    resource = pytest.importorskip("resource")
    old = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (n_bytes, old[1]))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, old)


@pytest.mark.parametrize('name, options', EXPORTS, ids=str)
@pytest.mark.parametrize('there', [True, False])
# The first failing write is that of the kernel's other thread, or the last
@pytest.mark.parametrize('room', [100, 300_000])
def test_a_failed_export_changes_nothing(tmp_path, name, options, there, room):
    file = tmp_path / name
    if there:
        file.write_bytes(b'the last good one')
    ball = Sphere(8, voxel_size=0.1)
    ball.render_volume()
    with pytest.raises(OSError) as failed, files_up_to(room):
        ball.export(file, **options)
    assert failed.value.errno == errno.EFBIG
    assert failed.value.filename == str(file)
    assert os.listdir(tmp_path) == ([name] if there else [])
    assert not there or file.read_bytes() == b'the last good one'


@pytest.mark.parametrize('save, name', [(save_stl, 'a.stl'),
                                        (save_3mf, 'a.3mf')])
def test_a_mesh_is_saved_whole_too(tmp_path, save, name):
    mesh = Sphere(4, voxel_size=0.2).render_surface_mesh()
    save(mesh, tmp_path / name)
    good = (tmp_path / name).read_bytes()
    with pytest.raises(OSError), files_up_to(1000):
        save(mesh, tmp_path / name)
    assert os.listdir(tmp_path) == [name]
    assert (tmp_path / name).read_bytes() == good


def test_a_folder_that_is_not_there_is_named(tmp_path):
    ball = Sphere(2, voxel_size=0.2)
    for name in ('part.stl', 'part.3mf'):
        file = tmp_path / 'none' / name
        with pytest.raises(FileNotFoundError) as failed:
            ball.export(file)
        assert failed.value.filename == str(file)


def test_a_link_and_the_rights_of_a_file_stay(tmp_path):
    (tmp_path / 'store').mkdir()
    real, link = tmp_path / 'store' / 'real.stl', tmp_path / 'part.stl'
    real.write_bytes(b'old')
    real.chmod(0o640)
    link.symlink_to(real)
    Sphere(2, voxel_size=0.2).export(link)
    assert link.is_symlink() and real.stat().st_size > 84
    assert stat.S_IMODE(real.stat().st_mode) == 0o640
    # A new one gets the rights that open() would give it
    (tmp_path / 'plain').write_bytes(b'')
    Sphere(2, voxel_size=0.2).export(tmp_path / 'new.stl')
    assert ((tmp_path / 'new.stl').stat().st_mode
            == (tmp_path / 'plain').stat().st_mode)


def test_what_cannot_be_renamed_is_written_directly(tmp_path):
    with whole_file(os.devnull) as name:
        assert name == os.devnull
    if os.geteuid() == 0:
        pytest.skip("root may write anywhere")
    file = tmp_path / 'part.stl'
    file.write_bytes(b'old')
    tmp_path.chmod(0o555)
    try:
        Sphere(2, voxel_size=0.2).export(file)
        assert file.stat().st_size > 84
    finally:
        tmp_path.chmod(0o755)
    file.chmod(0o444)
    before = file.read_bytes()
    with pytest.raises(PermissionError):
        Sphere(3, voxel_size=0.2).export(file)
    assert file.read_bytes() == before and os.listdir(tmp_path) == ['part.stl']


def test_an_interrupt_leaves_nothing(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        with whole_file(tmp_path / 'part.stl') as name:
            open(name, 'w').close()
            raise KeyboardInterrupt
    assert os.listdir(tmp_path) == []
