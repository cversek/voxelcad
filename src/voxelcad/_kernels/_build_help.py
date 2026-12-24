"""
What to do when the compiled kernel is missing: how this copy of VoxelCAD was
installed, which command builds the kernel for it, and what that command lacks.
"""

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
SOURCE = "_fused_parallel.pyx"

PACKAGE_DIR = Path(__file__).resolve().parents[1]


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


def build_command(install=None):
    """The shell command that builds the kernel for this copy."""
    install = install or find_install()
    if install['kind'] == 'checkout':
        # --force: a kernel that is there but broken can look up to date
        return (_join(['cd', install['source']]) + ' && '
                + _join([sys.executable, 'setup.py', 'build_ext', '--inplace',
                         '--force']))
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
        needed = ['setuptools', 'Cython', 'numpy']
    else:
        # pip fetches Cython and numpy for the build by itself
        needed = ['pip']
    missing += [f"the Python package {name}" for name in needed
                if importlib.util.find_spec(name) is None]
    if install['kind'] != 'package':
        source = Path(install['source'], 'src/voxelcad/_kernels', SOURCE)
        if not source.exists():
            missing.append(f"the kernel source {source}")
    return missing


def explain_import_error(exc, kernel_dir=PACKAGE_DIR / '_kernels'):
    """One line on why the kernel did not load."""
    text = f"{type(exc).__name__}: {exc}"
    built = sorted(p.name for p in Path(kernel_dir).glob('_fused_parallel.*')
                   if p.suffix in ('.so', '.pyd'))
    if not built:
        return f"it was not built ({text})"
    if isinstance(exc, ModuleNotFoundError):
        return (f"it was built for another Python than this one "
                f"({', '.join(built)}; {text})")
    return f"it is there ({', '.join(built)}) but does not load ({text})"
