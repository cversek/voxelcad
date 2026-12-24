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
import zipfile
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


def _build_help():
    from voxelcad._kernels import _build_help
    return _build_help


def _stub():
    """Source of a kernel that has every function, and compiles in a second."""
    text = (ROOT / 'src/voxelcad/_kernels/__init__.py').read_text()
    names = re.search(r'from \._fused_parallel import \((.*?)\)', text, re.S)
    return ''.join(f'{name} = len\n' for name in
                   names.group(1).replace(',', ' ').split())


def _state(root):
    """'True None', or 'False' and the reason."""
    return _python(root, """
import voxelcad._kernels as k
assert (k.evaluate_and_pack_cube is not None) is k.CYTHON_AVAILABLE
print(k.CYTHON_AVAILABLE, k.KERNEL_IMPORT_ERROR)
""").strip()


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
@posix_only
@pytest.mark.parametrize('openmp', [True, False])
def test_the_status_tells_a_kernel_of_one_thread(tmp_path, openmp):
    """pip hides what the build says about it."""
    root = _copy(tmp_path, pyx=_stub())
    env = {} if openmp else {'CC': _fake_cc(tmp_path, '-fopenmp')}
    code, out = _setup(root, 'build_ext', '--inplace', **env)
    assert code == 0, out
    if openmp and 'single-threaded' in out:
        pytest.skip("no OpenMP here")
    assert _python(root, "import voxelcad; "
                   "print(voxelcad.ENV.kernel_status()['openmp'])"
                   ).strip() == str(openmp)


@needs_setup
@pytest.mark.parametrize('pyx', [
    'x = 1\n', 'this is no Cython\n',
    'cdef extern from "no_such_header.h":\n    int y\nx = y\n'])
def test_a_build_asked_for_by_name_fails_when_it_fails(tmp_path, pyx):
    """Without --inplace, which would stumble over the missing file later."""
    root = _copy(tmp_path, pyx=pyx)
    compiler = '/bin/false' if pyx.startswith('x') else shutil.which('cc')
    code, out = _setup(root, 'build_ext', CC=compiler or 'cc')
    assert code != 0, out
    assert not _built(root)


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


# --- A kernel of another source ---

STALE = '_fused_parallel: it was built from another version of the source'


@needs_setup
def test_kernel_is_used_only_with_its_own_source(tmp_path):
    root = _copy(tmp_path, pyx=_stub())
    pyx = root / 'src/voxelcad/_kernels/_fused_parallel.pyx'
    code, out = _setup(root, 'build_ext', '--inplace')
    assert code == 0, out
    assert _state(root) == 'True None'
    # git may check the same text out with other line endings
    pyx.write_bytes(pyx.read_bytes().replace(b'\n', b'\r\n'))
    assert _state(root) == 'True None'

    pyx.write_text(_stub() + 'new = 1\n')
    assert _state(root).startswith('False ' + STALE)
    code, out = _setup(root, 'build_ext', '--inplace')
    assert code == 0, out
    assert _state(root) == 'True None'
    pyx.unlink()
    assert _state(root) == 'True None'


@needs_setup
def test_stale_kernel_is_reported_everywhere(tmp_path):
    root = _copy(tmp_path, pyx=_stub())
    assert _setup(root, 'build_ext', '--inplace')[0] == 0
    pyx = root / 'src/voxelcad/_kernels/_fused_parallel.pyx'
    pyx.write_text(_stub() + 'new = 1\n')
    out = _python(root, """
import warnings
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter('always')
    import voxelcad
print([str(w.message) for w in seen if 'kernel' in str(w.message)][0])
print('----')
status = voxelcad.ENV.kernel_status()
print(status['compiled'], status['use_cython'], status['reason'])
print(status['build_command'])
print('----')
""" + SMOOTH)
    command = 'setup.py build_ext --inplace --force'
    for part in out.split('----'):
        assert STALE in part
        assert f'_fused_parallel{EXT_SUFFIX}' in part
        assert command in part
    assert 'False False ' in out


@needs_setup
def test_kernel_without_a_stamp_is_stale(tmp_path):
    """One built before there were stamps, whatever functions it has."""
    root = _copy(tmp_path, pyx=_stub())
    setup = root / 'setup.py'
    text = setup.read_text()
    assert 'SOURCE_STAMP = ' in text
    setup.write_text(text.replace('SOURCE_STAMP = ', 'OTHER = '))
    assert _setup(root, 'build_ext', '--inplace')[0] == 0
    state = _state(root)
    assert state.startswith('False ') and STALE in state
    # Nor without the source to compare it with
    for source in (root / 'src/voxelcad/_kernels').glob('*.pyx'):
        source.unlink()
    state = _state(root)
    assert state.startswith('False ') and STALE in state


@needs_setup
def test_every_pyx_is_built_and_checked(tmp_path):
    """A second kernel needs no entry in a list."""
    root = _copy(tmp_path, pyx=_stub())
    folder = root / 'src/voxelcad/_kernels'
    second = folder / '_second.pyx'
    second.write_text('y = 1\n')
    code, out = _setup(root, 'build_ext', '--inplace')
    assert code == 0, out
    assert _state(root) == 'True None'

    second.write_text('y = 2\n')
    state = _state(root)
    assert state.startswith('False _second: it was built from another version')
    assert '_fused_parallel' not in state
    (folder / f'_second{EXT_SUFFIX}').unlink()
    state = _state(root)
    assert state.startswith('False _second: it was not built (')
    assert '_fused_parallel' not in state
    # Both are told
    (folder / '_fused_parallel.pyx').write_text(_stub() + 'new = 1\n')
    state = _state(root)
    assert STALE in state and '_second: it was not built (' in state


@needs_setup
def test_build_replaces_a_newer_kernel_of_another_source(tmp_path):
    """File times alone would call it up to date."""
    root = _copy(tmp_path, pyx=_stub())
    assert _setup(root, 'build_ext', '--inplace')[0] == 0
    kernels_built = _built(root)
    assert len(kernels_built) == 2  # in build/ and in src/
    stamp = _build_help().source_stamp(
        root / 'src/voxelcad/_kernels/_fused_parallel.pyx').encode()
    for kernel in kernels_built:
        data = kernel.read_bytes()
        assert stamp in data
        kernel.write_bytes(data.replace(stamp, b'0' * len(stamp)))
        if sys.platform == 'darwin':    # or it is killed for what it loads
            subprocess.run(['codesign', '--force', '--sign', '-', str(kernel)],
                           check=True)
    assert _state(root).startswith('False ' + STALE)
    code, out = _setup(root, 'build_ext', '--inplace')
    assert code == 0, out
    assert _state(root) == 'True None'


@needs_setup
def test_build_does_not_compile_twice(tmp_path):
    root = _copy(tmp_path, pyx=_stub())
    assert _setup(root, 'build_ext', '--inplace')[0] == 0
    before = [k.stat().st_mtime_ns for k in root.glob('build/lib*/**/*' + EXT_SUFFIX)]
    assert _setup(root, 'build_ext', '--inplace')[0] == 0
    assert before == [k.stat().st_mtime_ns
                      for k in root.glob('build/lib*/**/*' + EXT_SUFFIX)] != []


@needs_setup
@posix_only
def test_failed_build_does_not_pass_off_the_old_kernel(tmp_path):
    """build/ still holds the last one, and pip packs what is in there."""
    root = _copy(tmp_path, pyx=_stub())
    assert _setup(root, 'build')[0] == 0
    pyx = root / 'src/voxelcad/_kernels/_fused_parallel.pyx'
    pyx.write_text(_stub() + 'new = 1\n')
    code, out = _setup(root, 'build', CC='/bin/false')
    assert code == 0, out
    assert 'installed WITHOUT its compiled kernel' in out
    # The other kernel's source is as it was
    left = [k.name for k in root.glob('build/lib*/**/*' + EXT_SUFFIX)]
    assert left == ['_decimate' + EXT_SUFFIX]


@needs_setup
def test_wheel_carries_kernel_and_source(tmp_path):
    root = _copy(tmp_path, pyx=_stub())
    code, out = _setup(root, 'bdist_wheel')
    assert code == 0, out
    wheel, = (root / 'dist').glob('*.whl')
    site = tmp_path / 'site'
    with zipfile.ZipFile(wheel) as z:
        z.extractall(site / 'src')
    pyx = site / 'src/voxelcad/_kernels/_fused_parallel.pyx'
    assert pyx.exists()
    assert _state(site) == 'True None'
    pyx.write_text('another = 1\n')
    assert _state(site).startswith('False ' + STALE)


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
    """A kernel that lacks a function counts as missing altogether."""
    root = _copy(tmp_path)
    folder = root / 'src/voxelcad/_kernels'
    for source in folder.glob('*.pyx'):
        stamp = _build_help().source_stamp(source)
        source.with_suffix('.py').write_text(
            "evaluate_and_pack_cube = evaluate_and_pack_sphere = len\n"
            f"SOURCE_STAMP = {stamp!r}\n")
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
    help_ = _build_help()
    return help_.build_command(help_.find_install(package_dir))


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
def test_command_for_an_installed_copy(
        tmp_path, monkeypatch, direct_url, source):
    monkeypatch.setattr(_build_help(), '_use_uv', lambda: False)
    assert _command(_installed(tmp_path, direct_url)) == PIP + source


@posix_only
def test_command_for_a_folder_and_an_editable_install(tmp_path, monkeypatch):
    monkeypatch.setattr(_build_help(), '_use_uv', lambda: False)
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


def _without_pip(monkeypatch, uv):
    help_ = _build_help()
    find_spec, which = help_.importlib.util.find_spec, help_.shutil.which
    monkeypatch.setattr(help_.importlib.util, 'find_spec', lambda name:
                        None if name == 'pip' else find_spec(name))
    monkeypatch.setattr(help_.shutil, 'which', lambda name, **kw:
                        uv if name == 'uv' else which(name, **kw))
    return help_


@posix_only
def test_command_in_a_uv_environment(tmp_path, monkeypatch):
    """uv venv makes environments without pip."""
    help_ = _without_pip(monkeypatch, uv='/usr/bin/uv')
    command = ('uv pip install -v --python ' + sys.executable
               + ' --reinstall-package voxelcad --no-deps ')
    package = {'kind': 'package', 'source': 'git+https://x.org/v@1'}
    assert help_.build_command(package) == command + 'git+https://x.org/v@1'
    editable = {'kind': 'editable', 'source': str(tmp_path)}
    assert help_.build_command(editable) == command + f'-e {tmp_path}'
    assert not [m for m in help_.find_missing(package) if 'pip' in m]


@posix_only
def test_neither_pip_nor_uv(monkeypatch):
    help_ = _without_pip(monkeypatch, uv=None)
    package = {'kind': 'package', 'source': 'x'}
    assert help_.build_command(package) == PIP + 'x'
    assert [m for m in help_.find_missing(package) if 'pip' in m] == [
        'the Python package pip (python -m ensurepip installs it), or uv']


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
    assert '*.pyx' in missing
    # pip fetches Cython by itself, and brings the source along
    package = {'kind': 'package', 'source': 'x'}
    monkeypatch.setattr(_build_help.sysconfig, 'get_config_var',
                        lambda name: str(tmp_path))
    missing = _build_help.find_missing(package)
    assert len(missing) == 2
    assert 'C compiler' in missing[0]
    assert str(tmp_path / 'Python.h') in missing[1]
