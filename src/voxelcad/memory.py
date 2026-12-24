"""How much memory this process may still take."""
import os

import psutil


def _left_by_limit():
    """Under a limit on the address space (ulimit -v, prlimit --as)."""
    try:
        import resource
        limit, _ = resource.getrlimit(resource.RLIMIT_AS)
    except (ImportError, AttributeError, OSError, ValueError):
        return None                             # Windows has none
    if limit == resource.RLIM_INFINITY:
        return None
    return limit - psutil.Process().memory_info().vms


def _left_in_container(root='/sys/fs/cgroup', own='/proc/self/cgroup'):
    """Under the limits of this process's control group and those above it.

    Only version 2, which has one group for all.
    """
    left = None
    try:
        with open(own) as f:
            group = [line[3:].strip('/\n') for line in f
                     if line.startswith('0::')][0]
    except (OSError, IndexError):
        return None
    while True:
        folder = os.path.join(root, group)
        try:
            with open(os.path.join(folder, 'memory.max')) as f:
                limit = int(f.read())           # 'max' is no number
            with open(os.path.join(folder, 'memory.current')) as f:
                used = int(f.read())
            with open(os.path.join(folder, 'memory.stat')) as f:
                stat = dict(line.split() for line in f)
            # Files that were read are kept only while nobody needs the room
            here = limit - used + int(stat.get('inactive_file', 0))
            left = here if left is None else min(left, here)
        except (OSError, ValueError):
            pass
        if not group:
            return left
        group = os.path.dirname(group)


def free_memory():
    """Bytes that can still be had: what is free, or less under a limit."""
    limits = (psutil.virtual_memory().available, _left_by_limit(),
              _left_in_container())
    return max(1, min(limit for limit in limits if limit is not None))
