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


def number(name, value):
    """Refuse what is not one finite number."""
    if _numbers(name, value, "a number").size != 1:
        raise TypeError(f"{name} must be a number, got {value!r}")


def positive(name, value, or_zero=False):
    """Refuse a length that is not one positive number."""
    wanted = "0 or more" if or_zero else "a number above 0"
    array = _numbers(name, value, wanted)
    if array.size != 1:
        raise TypeError(f"{name} must be {wanted}, got {value!r}")
    if array.min() < 0 or not (or_zero or array.min() > 0):
        raise ValueError(f"{name} must be {wanted}, got {value!r}")


def whole(name, value):
    """A whole number from 1 on, as an int."""
    number(name, value)
    if value != int(value) or value < 1:
        raise ValueError(f"{name} must be a whole number from 1 on, got "
                         f"{value!r}")
    return int(value)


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


def flag(name, value, advice=None):
    """Refuse a number where True or False belongs, as in Cube(40, 30, 20)."""
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be True or False, got {value!r}"
                        + (f". {advice}" if advice else ""))


def second_is_voxel_size(value, sides, advice=None):
    """Tell when a number was meant as something else than the voxel size.

    Cube(10, True) and Cube(40, 30) hand it on as voxel_size.  Voxels larger
    than the whole part are refused.  Thin parts are not looked at: a coarse
    preview leaves them out on purpose.
    """
    if value is None:
        return
    advice = f". {advice}" if advice else ""
    try:
        finest = voxel_size(value).min()
    except (TypeError, ValueError) as error:
        raise type(error)(f"{error}{advice}") from None
    longest = float(np.max(sides))
    # A mesh is known to float32: one of a single voxel can be a hair smaller
    if finest > longest * 1.001:
        raise ValueError(f"voxel_size={value!r} is larger than the whole part, "
                         f"which is {longest:g} long{advice}")
    if finest > longest/2:
        warn(f"voxel_size={value!r} is more than half of the whole part, which "
             f"is {longest:g} long: nothing of its shape is left{advice}")
