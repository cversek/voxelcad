"""What a user hands in: refuse what makes no sense, and say what is expected."""
import sys
import warnings

import numpy as np


def warn(text, category=UserWarning):
    """A warning that points at the user's line, however deep we are."""
    level, frame = 1, sys._getframe(0)
    while frame.f_back is not None and (
            frame.f_globals.get('__name__', '').split('.')[0] == 'voxelcad'):
        level, frame = level + 1, frame.f_back
    warnings.warn(text, category, stacklevel=level)


def _numbers(name, value, wanted):
    """value as an array of floats; True, text and nan are no numbers."""
    try:
        array = np.asarray(value)
    except ValueError:                  # lists of different lengths
        array = None
    if array is None or array.dtype.kind not in 'iuf':
        raise TypeError(f"{name} must be {wanted}, got {value!r}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be {wanted}, got {value!r}")
    return array.astype(float)


def three(name, value, wanted, single=False, above_zero=False):
    """value as three floats; with single, one number stands for all three."""
    array = _numbers(name, value, wanted)
    if array.shape != (3,) and not (single and array.shape in ((), (1,))):
        raise ValueError(f"{name} must be {wanted}, got {value!r}")
    if above_zero and array.min() <= 0:
        raise ValueError(f"{name} must be {wanted}, got {value!r}")
    return array * np.ones(3)


def voxel_size(value):
    """A voxel size as three floats."""
    return three("voxel_size", value, "a number above 0, or three of them",
                 single=True, above_zero=True)
