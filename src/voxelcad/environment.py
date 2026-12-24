""" This module defines shared defaults that can be overrriden by the user.
"""
import os
import warnings


def _get_log_level():
    """Resolve log level: env var > pyproject.toml > default WARNING.

    Priority:
        1. VOXELCAD_LOG_LEVEL environment variable (e.g. "DEBUG", "INFO")
        2. [tool.voxelcad].log_level in pyproject.toml (for dev branches)
        3. "WARNING" (release default — silent)
    """
    env_val = os.environ.get('VOXELCAD_LOG_LEVEL')
    if env_val:
        return env_val.upper()
    try:
        import tomllib
    except ImportError:
        try:
            import tomli as tomllib  # type: ignore[no-redef]
        except ImportError:
            return 'WARNING'
    try:
        import pathlib
        pyproject = pathlib.Path(__file__).parent.parent.parent / 'pyproject.toml'
        if pyproject.exists():
            with open(pyproject, 'rb') as f:
                cfg = tomllib.load(f)
            return cfg.get('tool', {}).get('voxelcad', {}).get(
                'log_level', 'WARNING').upper()
    except Exception:
        pass
    return 'WARNING'


log_level = _get_log_level()

voxel_size = 0.01 # 10 microns

# Auto-detect Cython availability; user can override to False for testing
from voxelcad import _kernels

use_cython = _kernels.CYTHON_AVAILABLE

if not use_cython:
    warnings.warn(
        "VoxelCAD's compiled kernel is not available. Rendering will be slow, "
        "and the default smoothing export will not work.\n"
        + _kernels.build_advice(),
        stacklevel=1,
    )


def kernel_status():
    """Tell whether VoxelCAD runs on its compiled kernel.

    Returns:
        dict with
        'compiled': True if the kernel is there, loads, and was built from
            the source that is here.
        'use_cython': True if rendering uses it: it is compiled, and
            ENV.use_cython was not set to False to force the NumPy path.
            Export and smoothing use the kernel whenever it is compiled.
        'openmp': False if it was built without OpenMP, and so runs on one
            thread; None if that is not known.
        'reason': why it is not available, None if it is.
        'missing': list of what a build needs and does not find.
        'build_command': shell command that builds it for this installation.
    """
    compiled = _kernels.CYTHON_AVAILABLE
    return {
        'compiled': compiled,
        'use_cython': bool(use_cython and compiled),
        'openmp': (getattr(_kernels._fused_parallel, 'OPENMP', None)
                   if compiled else None),
        'reason': _kernels.KERNEL_IMPORT_ERROR,
        'missing': [] if compiled else _kernels._build_help.find_missing(),
        'build_command': _kernels._build_help.build_command(),
    }


# Auto-detect tqdm for progress bars in mesh smoothing etc.
try:
    import tqdm as _tqdm  # noqa: F401
    progress_bar = True
except ImportError:
    progress_bar = False