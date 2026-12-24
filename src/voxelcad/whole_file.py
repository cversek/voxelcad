"""Files that are there as a whole, or not at all."""
import contextlib
import os
import uuid


@contextlib.contextmanager
def whole_file(filename):
    """Give the name of a file to write, which becomes `filename` at the end.

    It lies in the same folder.  If the writing fails, on a full disk for
    example, it is removed and what `filename` held before is still there: half
    a mesh opens in a slicer without a word.  While both are there they take
    the room of both.

    A link stays a link, to the new file.  A device, a pipe and a file in a
    folder that takes no new ones are written directly.
    In a shared folder, somebody else's file is yours afterwards: it is a new one.
    """
    filename = os.fspath(filename)
    target = os.path.realpath(filename)
    there = os.path.exists(target)
    folder, name = os.path.split(target)
    if there and not (os.path.isfile(target) and os.access(folder, os.W_OK)):
        yield filename
        return
    if there and not os.access(target, os.W_OK):
        # Renaming would replace what is protected against writing
        open(target, 'ab').close()
    part = os.path.join(folder, f".{uuid.uuid4().hex}.part")
    try:
        # Not by tempfile, whose files are for their owner alone
        os.close(os.open(part, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
        if there:
            os.chmod(part, os.stat(target).st_mode & 0o777)
        yield part
        os.replace(part, target)
    except BaseException as error:
        with contextlib.suppress(OSError):
            os.remove(part)
        if isinstance(error, OSError) and error.filename in (part, None) \
                and error.errno is not None:
            raise OSError(error.errno, os.strerror(error.errno),
                          filename) from None
        raise
