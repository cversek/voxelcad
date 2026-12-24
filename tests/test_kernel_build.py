"""Building the compiled kernel, and what a user reads when it is missing.

The build tests run setup.py on a copy of the package; most swap the kernel for
a one-line module, since it is the build steps that count here. No network.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import tarfile
from pathlib import Path

import pytest

import voxelcad
import voxelcad._kernels as kernels
import voxelcad.environment as ENV

ROOT = Path(__file__).resolve().parents[1]
EXT_SUFFIX = sysconfig.get_config_var('EXT_SUFFIX')

needs_setup = pytest.mark.skipif(
    not (ROOT / 'setup.py').exists(), reason="not a source checkout")
posix_only = pytest.mark.skipif(os.name != 'posix', reason="uses sh")


def _copy(tmp_path, pyx=None):
    """A copy of the sources without any built kernel."""
    dst = tmp_path / 'my copy'  # a space, as paths of users have
    dst.mkdir()
    for name in ('setup.py', 'pyproject.toml', 'README.md', 'LICENSE'):
        shutil.copy(ROOT / name, dst)
    shutil.copytree(ROOT / 'src', dst / 'src', ignore=shutil.ignore_patterns(
        '*.so', '*.pyd', '*.c', '__pycache__', '*.egg-info'))
    if pyx is not None:
        (dst / 'src/voxelcad/_kernels/_fused_parallel.pyx').write_text(pyx)
    return dst


def _setup(root, *args, **env):
    run = subprocess.run([sys.executable, 'setup.py', *args], cwd=root,
                         env={**os.environ, **env}, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return run.returncode, run.stdout


def _python(root, code):
    run = subprocess.run(
        [sys.executable, '-W', 'ignore', '-c', code], cwd=root, text=True,
        env={**os.environ, 'PYTHONPATH': str(root / 'src')},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert run.returncode == 0, run.stderr
    return run.stdout


def _built(root):
    return list(root.rglob('_fused_parallel*' + EXT_SUFFIX))


def _fake_cc(tmp_path, refuse):
    """A C compiler that fails on an argument or an #include `refuse`."""
    real = shutil.which('gcc') or shutil.which('cc')
    if real is None:
        pytest.skip("no C compiler")
    cc = tmp_path / 'fakecc'
    cc.write_text(f'''#!/bin/sh
for a in "$@"; do
  [ "$a" = "{refuse}" ] && exit 1
  case "$a" in *.c) grep -q "#include <{refuse}>" "$a" && exit 1;; esac
done
exec "{real}" "$@"
''')
    cc.chmod(0o755)
    return str(cc)


# --- Build ---

@needs_setup
def test_any_build_compiles_the_kernel(tmp_path):
    """pip runs bdist_wheel or editable_wheel, never build_ext by name."""
    root = _copy(tmp_path, pyx="x = 1\n")
    code, out = _setup(root, 'build')
    assert code == 0, out
    assert _built(root), out


@needs_setup
def test_build_ext_inplace_still_works(tmp_path):
    root = _copy(tmp_path, pyx="x = 1\n")
    code, out = _setup(root, 'build_ext', '--inplace')
    assert code == 0, out
    assert (root / f'src/voxelcad/_kernels/_fused_parallel{EXT_SUFFIX}').exists()
    # A finished build does not claim the opposite
    assert 'WITHOUT' not in out


@needs_setup
@pytest.mark.parametrize('command', [['build'], ['build_ext', '--force']],
                         ids=['pip', 'build_ext'])
def test_rebuild_replaces_a_broken_kernel(tmp_path, command):
    """The advised commands help although the broken file is the newest."""
    root = _copy(tmp_path, pyx="x = 1\n")
    assert _setup(root, 'build')[0] == 0
    kernel, = _built(root)
    kernel.write_bytes(b'broken')
    code, out = _setup(root, *command)
    assert code == 0, out
    assert kernel.stat().st_size > 1000


@needs_setup
@posix_only
def test_no_compiler_leaves_the_kernel_out_and_says_so(tmp_path):
    root = _copy(tmp_path)
    code, out = _setup(root, 'build', CC='/bin/false')
    assert code == 0, out
    assert not _built(root)
    assert 'no working C compiler' in out
    assert 'installed WITHOUT its compiled kernel' in out


@needs_setup
@posix_only
def test_explicit_build_ext_fails_without_compiler(tmp_path):
    root = _copy(tmp_path)
    code, out = _setup(root, 'build_ext', '--inplace', CC='/bin/false')
    assert code != 0
    assert 'no working C compiler' in out


@needs_setup
@posix_only
def test_missing_python_headers_are_named(tmp_path):
    root = _copy(tmp_path)
    code, out = _setup(root, 'build', CC=_fake_cc(tmp_path, 'Python.h'))
    assert code == 0, out
    assert not _built(root)
    assert 'does not find Python.h' in out
    assert 'python3-dev' in out


@needs_setup
@posix_only
def test_no_openmp_builds_single_threaded(tmp_path):
    root = _copy(tmp_path, pyx="x = 1\n")
    code, out = _setup(root, 'build', CC=_fake_cc(tmp_path, '-fopenmp'))
    assert code == 0, out
    assert 'single-threaded' in out
    assert _built(root), out


@needs_setup
def test_metadata_needs_neither_cython_nor_numpy(tmp_path):
    """And no compiler: only the version and the like are asked for."""
    root = _copy(tmp_path)
    code = ("import sys; sys.modules['Cython'] = sys.modules['numpy'] = None; "
            "sys.argv = ['setup.py', 'egg_info']; "
            "exec(open('setup.py').read())")
    run = subprocess.run([sys.executable, '-c', code], cwd=root, text=True,
                         env={**os.environ, 'CC': '/bin/false'},
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert run.returncode == 0, run.stdout
    sources = (root / 'src/voxelcad.egg-info/SOURCES.txt').read_text()
    assert '_fused_parallel.pyx' in sources


@needs_setup
def test_sdist_carries_the_kernel_source(tmp_path):
    root = _copy(tmp_path)
    code, out = _setup(root, 'sdist')
    assert code == 0, out
    archive, = (root / 'dist').glob('*.tar.gz')
    with tarfile.open(archive) as tar:
        names = tar.getnames()
    for name in ('setup.py', 'src/voxelcad/_kernels/_fused_parallel.pyx'):
        assert any(n.endswith('/' + name) for n in names), name


@needs_setup
def test_pyproject_declares_what_build_and_import_need():
    text = (ROOT / 'pyproject.toml').read_text()
    requires = re.search(r'^requires = \[(.*)\]$', text, re.M).group(1)
    assert '"Cython>=3' in requires
    # Built against numpy 1.x the kernel would not load on numpy 2
    assert '"numpy>=2' in requires
    depends = re.search(r'^dependencies = \[(.*?)^\]', text, re.M | re.S).group(1)
    for name in ('numpy', 'psutil', 'pyvista', 'scipy'):
        assert f'"{name}' in depends, name
    urls = text.split('[project.urls]')[1].split('\n[')[0]
    assert re.findall(r'github\.com/([\w-]+/[\w-]+)', urls) == [
        'cversek/voxelcad'] * urls.count('http')


# --- Run time ---

SMOOTH = """
from voxelcad import Sphere
try:
    Sphere(r=5, voxel_size=1.).render_surface_mesh(method='fast_smooth')
except RuntimeError as exc:
    print(exc)
"""


@needs_setup
def test_error_names_reason_and_command(tmp_path):
    root = _copy(tmp_path)
    out = _python(root, SMOOTH)
    assert 'it was not built' in out
    assert f"cd '{root}' && {sys.executable} setup.py build_ext --inplace --force" in out


@needs_setup
def test_broken_kernel_shows_the_import_error(tmp_path):
    root = _copy(tmp_path)
    name = f'_fused_parallel{EXT_SUFFIX}'
    (root / 'src/voxelcad/_kernels' / name).write_bytes(b'not a library' * 99)
    out = _python(root, SMOOTH)
    assert f'it is there ({name}) but does not load (ImportError: ' in out


@needs_setup
def test_kernel_of_another_python_is_recognized(tmp_path):
    root = _copy(tmp_path)
    name = '_fused_parallel.cpython-27-x86_64-linux-gnu.so'
    (root / 'src/voxelcad/_kernels' / name).write_bytes(b'')
    out = _python(root, SMOOTH)
    assert f'built for another Python than this one ({name}' in out


@needs_setup
def test_outdated_kernel_is_not_half_used(tmp_path):
    """A kernel without the newest functions counts as missing altogether."""
    root = _copy(tmp_path)
    # A .py stands in for the old kernel: it imports the same way
    (root / 'src/voxelcad/_kernels/_fused_parallel.py').write_text(
        "evaluate_and_pack_cube = evaluate_and_pack_sphere = len\n")
    out = _python(root, """
import voxelcad._kernels as k
print(k.CYTHON_AVAILABLE, k.evaluate_and_pack_cube, k.KERNEL_IMPORT_ERROR)
""")
    assert out.startswith('False None ')
    assert 'evaluate_and_pack_cylinder' in out


@needs_setup
def test_numpy_paths_work_without_the_kernel(tmp_path):
    out = _python(_copy(tmp_path), """
from voxelcad import Sphere, ENV
s = Sphere(r=5, voxel_size=0.5)
s.export('x.stl', method='cdt')
status = ENV.kernel_status()
print(status['compiled'], status['use_cython'], ENV.use_cython)
print(s.render_surface_mesh(method='cdt').volume)
""").split()
    assert out[:3] == ['False'] * 3
    assert float(out[3]) == pytest.approx(523.6, rel=0.05)


def test_status_follows_the_flags(monkeypatch):
    status = voxelcad.ENV.kernel_status()
    assert status['compiled'] is kernels.CYTHON_AVAILABLE
    assert status['use_cython'] is ENV.use_cython
    assert (status['reason'] is None) is status['compiled']
    monkeypatch.setattr(ENV, 'use_cython', False)
    assert ENV.kernel_status()['use_cython'] is False
    # Asking for a kernel that is not there does not make it used
    monkeypatch.setattr(ENV, 'use_cython', True)
    monkeypatch.setattr(kernels, 'CYTHON_AVAILABLE', False)
    status = ENV.kernel_status()
    assert (status['compiled'], status['use_cython']) == (False, False)


def _installed(tmp_path, direct_url):
    """The package directory of a copy in a made-up site-packages."""
    site = tmp_path / 'site-packages'
    info = site / 'voxelcad-0.1.dist-info'
    info.mkdir(parents=True)
    (info / 'METADATA').write_text('Name: voxelcad\nVersion: 0.1\n')
    if direct_url is not None:
        (info / 'direct_url.json').write_text(json.dumps(direct_url))
    return site / 'voxelcad'


def _command(package_dir):
    from voxelcad._kernels import _build_help
    return _build_help.build_command(_build_help.find_install(package_dir))


PIP = f'{sys.executable} -m pip install -v --force-reinstall --no-deps '


@pytest.mark.parametrize('direct_url, source', [
    ({'url': 'https://github.com/cversek/voxelcad',
      'vcs_info': {'vcs': 'git', 'commit_id': 'abc123'}},
     'git+https://github.com/cversek/voxelcad@abc123'),
    ({'url': 'https://example.org/voxelcad-0.1.tar.gz', 'archive_info': {}},
     'https://example.org/voxelcad-0.1.tar.gz'),
    # The folder it came from is gone, or pip noted nothing
    ({'url': 'file:///no/such/folder', 'dir_info': {}},
     'git+https://github.com/cversek/voxelcad'),
    (None, 'git+https://github.com/cversek/voxelcad'),
], ids=['git', 'archive', 'folder-gone', 'unknown'])
@posix_only
def test_command_for_an_installed_copy(tmp_path, direct_url, source):
    assert _command(_installed(tmp_path, direct_url)) == PIP + source


@posix_only
def test_command_for_a_folder_and_an_editable_install(tmp_path, monkeypatch):
    root = tmp_path / 'checkout'
    (root / 'src').mkdir(parents=True)
    (root / 'setup.py').write_text('')
    url = {'url': root.as_uri(), 'dir_info': {}}
    package = _installed(tmp_path, url)
    assert _command(package) == PIP + str(root)

    editable = root / 'src' / 'voxelcad'
    monkeypatch.syspath_prepend(str(package.parent))
    # Installed from this folder, but not running from it
    assert _command(editable).endswith('setup.py build_ext --inplace --force')
    url['dir_info']['editable'] = True
    (package.parent / 'voxelcad-0.1.dist-info/direct_url.json').write_text(
        json.dumps(url))
    assert _command(editable) == PIP + '-e ' + str(root)


@posix_only
def test_missing_tools_are_named(tmp_path, monkeypatch):
    from voxelcad._kernels import _build_help
    checkout = {'kind': 'checkout', 'source': str(tmp_path)}
    monkeypatch.setenv('CC', 'no-such-compiler -O2')
    monkeypatch.setattr(_build_help.importlib.util, 'find_spec',
                        lambda name: None if name == 'Cython' else name)
    missing = ' / '.join(_build_help.find_missing(checkout))
    assert 'C compiler' in missing
    assert 'Python package Cython' in missing
    assert 'numpy' not in missing
    assert '_fused_parallel.pyx' in missing
    # pip fetches Cython by itself, and brings the source along
    package = {'kind': 'package', 'source': 'x'}
    monkeypatch.setattr(_build_help.sysconfig, 'get_config_var',
                        lambda name: str(tmp_path))
    missing = _build_help.find_missing(package)
    assert len(missing) == 2
    assert 'C compiler' in missing[0]
    assert str(tmp_path / 'Python.h') in missing[1]
