"""
What to do when the compiled kernel is missing: how this copy of VoxelCAD was
installed, which command builds the kernel for it, and what that command lacks.
Also the stamp that ties a kernel to its source. setup.py runs this file too,
so it imports the standard library only.
"""

import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

HOME = "git+https://github.com/cversek/voxelcad"

PACKAGE_DIR = Path(__file__).resolve().parents[1]
KERNEL_DIR = PACKAGE_DIR / '_kernels'


class KernelError(ImportError):
    """Kernels that are not usable, each with its name and the reason."""


def source_stamp(path):
    """Hash of a kernel source. Line endings do not count: git changes them."""
    text = Path(path).read_bytes().replace(b'\r\n', b'\n')
    return hashlib.sha256(text).hexdigest()


def is_stale(kernel):
    """True if the imported kernel was compiled from another source.

    setup.py compiles SOURCE_STAMP into it. A kernel without one is older than
    the stamps. An installed copy may lack the .pyx; then any stamp will do.
    """
    stamp = getattr(kernel, 'SOURCE_STAMP', None)
    source = KERNEL_DIR / (kernel.__name__.rpartition('.')[2] + '.pyx')
    return stamp is None or (source.exists() and stamp != source_stamp(source))


def _find_built(name='*'):
    """File names of the compiled kernels, for this or another Python."""
    return sorted(p.name for p in KERNEL_DIR.glob(f'{name}.*')
                  if p.suffix in ('.so', '.pyd'))


def check_kernels():
    """Import each kernel; raise KernelError unless all belong to this source.

    There is one for each .pyx file, as in setup.py. Without any .pyx those
    that are built are checked. They are used all or none: a build makes all.
    """
    names = (sorted(p.stem for p in KERNEL_DIR.glob('*.pyx'))
             or sorted({f.split('.')[0] for f in _find_built()}))
    problems = []
    for name in names:
        try:
            kernel = importlib.import_module(f'voxelcad._kernels.{name}')
        except Exception as exc:
            problems.append(explain_import_error(exc, name))
        else:
            if is_stale(kernel):
                problems.append(
                    f"{name}: it was built from another version of the source "
                    f"({Path(kernel.__file__).name})")
    if problems:
        raise KernelError('; '.join(problems))


def _join(args):
    args = [str(a) for a in args]
    return subprocess.list2cmdline(args) if os.name == 'nt' else shlex.join(args)


def _local_path(url):
    """Path of a file:// URL if it still exists, else None."""
    parts = urlparse(url)
    if parts.scheme != 'file':
        return None
    path = Path(url2pathname(parts.path))
    return path if path.exists() else None


def _direct_urls(path):
    """What pip noted about the origin of the voxelcad copies found on path."""
    for dist in importlib.metadata.distributions(name='voxelcad', path=path):
        text = dist.read_text('direct_url.json')
        if text:
            yield json.loads(text)


def find_install(package_dir=PACKAGE_DIR):
    """How this copy was installed.

    Returns:
        dict with 'kind': 'editable' (pip install -e), 'checkout' (a source
        tree on the path) or 'package' (copied into site-packages), and
        'source': the checkout, or what to hand to pip.
    """
    package_dir = Path(package_dir)
    root = package_dir.parents[1]
    if package_dir.parent.name == 'src' and (root / 'setup.py').exists():
        for info in _direct_urls(sys.path):
            path = _local_path(info['url'])
            if (info.get('dir_info', {}).get('editable') and path is not None
                    and path.resolve() == root.resolve()):
                return {'kind': 'editable', 'source': str(root)}
        return {'kind': 'checkout', 'source': str(root)}
    # Only the metadata next to this package speaks for it
    for info in _direct_urls([str(package_dir.parent)]):
        if 'vcs_info' in info:
            vcs = info['vcs_info']
            source = f"{vcs['vcs']}+{info['url']}@{vcs['commit_id']}"
            return {'kind': 'package', 'source': source}
        path = _local_path(info['url'])
        if path is not None:
            return {'kind': 'package', 'source': str(path)}
        if urlparse(info['url']).scheme in ('http', 'https'):
            return {'kind': 'package', 'source': info['url']}
    return {'kind': 'package', 'source': HOME}


def _has_module(name):
    return importlib.util.find_spec(name) is not None


def _use_uv():
    """True where uv has to install: "uv venv" leaves pip out."""
    return not _has_module('pip') and shutil.which('uv') is not None


def build_command(install=None):
    """The shell command that builds the kernel for this copy."""
    install = install or find_install()
    if install['kind'] == 'checkout':
        # --force: a kernel that is there but broken can look up to date
        return (_join(['cd', install['source']]) + ' && '
                + _join([sys.executable, 'setup.py', 'build_ext', '--inplace',
                         '--force']))
    if _use_uv():
        # Reinstalling makes uv build anew too, whatever is in its cache
        args = ['uv', 'pip', 'install', '-v', '--python', sys.executable,
                '--reinstall-package', 'voxelcad', '--no-deps']
        if install['kind'] == 'editable':
            args.append('-e')
        return _join(args + [install['source']])
    # -v because pip hides why a kernel was left out. A bare URL, not
    # "voxelcad @ URL": for that pip would take its cached wheel, which may be
    # the one without the kernel.
    args = [sys.executable, '-m', 'pip', 'install', '-v', '--force-reinstall',
            '--no-deps']
    if install['kind'] == 'editable':
        args.append('-e')
    return _join(args + [install['source']])


def find_compiler():
    """Path of the C compiler a build would use, or None."""
    command = (os.environ.get('CC') or sysconfig.get_config_var('CC')
               or ('cl' if os.name == 'nt' else 'cc'))
    words = shlex.split(command, posix=os.name != 'nt')
    return shutil.which(words[0]) if words else None


def find_missing(install=None):
    """What build_command() needs and does not find, as a list of strings."""
    install = install or find_install()
    missing = []
    if find_compiler() is None:
        missing.append("a C compiler (gcc or clang)")
    # Linux distributions package the headers apart from Python
    headers = Path(sysconfig.get_config_var('INCLUDEPY')
                   or sysconfig.get_path('include'))
    if not (headers / 'Python.h').exists():
        missing.append(f"the Python headers ({headers / 'Python.h'}; "
                       f"Debian and Ubuntu: python3-dev)")
    if install['kind'] == 'checkout':
        missing += [f"the Python package {name}"
                    for name in ('setuptools', 'Cython', 'numpy')
                    if not _has_module(name)]
    elif not _has_module('pip') and not _use_uv():
        # Either fetches Cython and numpy for the build by itself
        missing.append("the Python package pip (python -m ensurepip installs "
                       "it), or uv")
    if install['kind'] != 'package':
        sources = Path(install['source'], 'src/voxelcad/_kernels')
        if not any(sources.glob('*.pyx')):
            missing.append(f"the kernel sources {sources / '*.pyx'}")
    return missing


def explain_import_error(exc, name=None):
    """One line on why the kernel did not load."""
    if isinstance(exc, KernelError):
        return str(exc)
    if name is None:
        name = (getattr(exc, 'name', None) or 'kernel').rpartition('.')[2]
    text = f"{type(exc).__name__}: {exc}"
    built = _find_built(name)
    if not built:
        return f"{name}: it was not built ({text})"
    if isinstance(exc, ModuleNotFoundError):
        return (f"{name}: it was built for another Python than this one "
                f"({', '.join(built)}; {text})")
    return f"{name}: it is there ({', '.join(built)}) but does not load ({text})"
