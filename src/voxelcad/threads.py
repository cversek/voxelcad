"""How many threads the compiled kernel and SciPy may use."""
import os


def thread_limit():
    """The lower of OMP_NUM_THREADS and OMP_THREAD_LIMIT, None without them.

    Read at each call, so os.environ can be changed while Python runs.  What
    is no number from 1 on counts as not set, as in OpenMP itself.
    """
    # OMP_NUM_THREADS can be a list, one number for each level of nesting
    first = [os.environ.get(name, '').split(',')[0].strip()
             for name in ('OMP_NUM_THREADS', 'OMP_THREAD_LIMIT')]
    return min((int(n) for n in first if n.isdecimal() and int(n) > 0),
               default=None)
