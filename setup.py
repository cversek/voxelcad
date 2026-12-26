"""
Build configuration for VoxelCAD Cython extensions.

Usage:
    pip install .                            # compiles the kernel by itself
    python setup.py build_ext --inplace      # compiles it in a source checkout

`pip install` goes on without the kernel when it cannot be compiled: geometry
evaluation then uses the NumPy path, 10-60x slower, and the default smoothing
export raises an error that says how to build the kernel. An explicit
`build_ext` fails instead, because the kernel is all it was asked for.

(working with Craig Wm. Versek <cversek@gmail.com>)
"""

import glob
import os
import platform
import runpy
import subprocess
import tempfile

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
from setuptools.errors import CompileError

# Each .pyx in there becomes a module of the same name
KERNEL_DIR = "src/voxelcad/_kernels"
# The package itself cannot be imported here, it needs numpy and more
source_stamp = runpy.run_path(
    os.path.join(KERNEL_DIR, "_build_help.py"))['source_stamp']

OPENMP_PROBE = """
#include <omp.h>
int main(void) {
    int n = 0;
    #pragma omp parallel for reduction(+:n)
    for (int i = 0; i < 4; i++) n += omp_get_num_threads();
    return n == 0;
}
"""
PLAIN_PROBE = "int main(void) { return 0; }\n"
PYTHON_PROBE = "#include <Python.h>\n" + PLAIN_PROBE

# Added to the copy of the .pyx that is compiled. A C string, since Cython
# compresses its own ones and is_current() looks for the stamp in the file.
STAMP_LINES = """
cdef extern from *:
    '''
    static const char voxelcad_source_stamp[] = "{stamp}";
    #ifdef _OPENMP
    static const int voxelcad_openmp = 1;
    #else
    static const int voxelcad_openmp = 0;
    #endif
    '''
    const char voxelcad_source_stamp[]
    const int voxelcad_openmp
OPENMP = bool(voxelcad_openmp)
SOURCE_STAMP = voxelcad_source_stamp.decode("ascii")
"""

NO_OPENMP = {'compile': [], 'link': [], 'include': [], 'library': []}


def get_openmp_flags():
    """Get platform-specific OpenMP compile/link flags."""
    system = platform.system()

    if system == 'Darwin':
        # macOS: Apple clang needs -Xpreprocessor and libomp from Homebrew
        try:
            prefix = subprocess.check_output(
                ['brew', '--prefix', 'libomp']
            ).decode().strip()
            return {
                'compile': ['-Xpreprocessor', '-fopenmp'],
                'link': ['-lomp'],
                'include': [prefix + '/include'],
                'library': [prefix + '/lib'],
            }
        except (subprocess.CalledProcessError, FileNotFoundError):
            print("WARNING: libomp not found. Install with: brew install libomp")
            return NO_OPENMP
    else:
        # Linux: the compiler picks its own runtime (gcc libgomp, clang libomp)
        return {
            'compile': ['-fopenmp'],
            'link': ['-fopenmp'],
            'include': [],
            'library': [],
        }


class BuildKernel(build_ext):
    """build_ext that needs numpy, Cython and a compiler only when it builds.

    Metadata and sdist commands also read ext_modules, and must work without.
    """

    def build_extensions(self):
        # Only the user typing "build_ext" puts it in this list, pip does not
        required = 'build_ext' in self.distribution.commands
        for ext in self.extensions:
            ext.optional = not required
        # A kernel left in build/ may be the broken one that a reinstall is to
        # replace, and "up to date" only compares file times
        self.force = (self.force or not required
                      or not all(map(self.is_current, self.extensions)))
        declared = [ext.sources for ext in self.extensions]
        kernels = ', '.join(ext.name for ext in self.extensions)
        try:
            self.prepare_extensions()
        except Exception as exc:
            if required:
                raise CompileError(f"cannot build {kernels}: {exc}")
            self.warn(f"cannot build {kernels}: {exc}")
        else:
            super().build_extensions()
        # Commands that run after this one list the sources of the package
        for ext, sources in zip(self.extensions, declared):
            ext.sources = sources
        for ext in self.extensions:
            if not self.is_current(ext):
                self.warn(
                    f"VoxelCAD is installed WITHOUT its compiled kernel "
                    f"({ext.name}), see the messages above. Rendering will be "
                    f"slow and the default smoothing export will not work.")
                # One of another source would only be refused at the import, with
                # that for a reason and not what went wrong here
                if os.path.exists(self.get_ext_fullpath(ext.name)):
                    os.remove(self.get_ext_fullpath(ext.name))

    def is_current(self, ext):
        """True if the kernel is built, and from the source as it is now."""
        try:
            with open(self.get_ext_fullpath(ext.name), 'rb') as f:
                return source_stamp(ext.sources[0]).encode() in f.read()
        except OSError:
            return False

    def write_stamped_source(self, source):
        """Copy the .pyx to the build folder, with its stamp added.

        The kernel then has a SOURCE_STAMP, which voxelcad compares with the
        .pyx next to it when it is imported (_build_help.is_stale).
        """
        path = os.path.join(self.build_temp, os.path.basename(source))
        lines = STAMP_LINES.format(stamp=source_stamp(source))
        with open(source, 'rb') as f:
            text = f.read() + lines.encode()
        os.makedirs(self.build_temp, exist_ok=True)
        if self.force or not os.path.exists(path):
            with open(path, 'wb') as f:
                f.write(text)
        return path

    def prepare_extensions(self):
        """Fill in what depends on this machine: flags, headers, C sources."""
        omp = self.find_openmp()
        if not self.can_build(PYTHON_PROBE, NO_OPENMP):
            raise RuntimeError(
                "the compiler does not find Python.h (install the headers of "
                "this Python, on Debian and Ubuntu: apt install python3-dev)")
        try:
            import numpy as np
            from Cython.Build import cythonize
        except ImportError as exc:
            raise RuntimeError(
                f"{exc} (install it first: pip install numpy Cython)")
        for ext in self.extensions:
            ext.sources = [self.write_stamped_source(ext.sources[0])]
            ext.include_dirs += [np.get_include()] + omp['include']
            ext.library_dirs += omp['library']
            ext.extra_compile_args += omp['compile']
            ext.extra_link_args += omp['link']
        built = cythonize(self.extensions, force=self.force,
                          compiler_directives={'language_level': "3"})
        for ext, new in zip(self.extensions, built):
            ext.sources = new.sources

    def find_openmp(self):
        """OpenMP flags that work here, or none for a single-threaded kernel."""
        omp = get_openmp_flags()
        if omp['compile'] and self.can_build(OPENMP_PROBE, omp):
            return omp
        # The compiler itself may be what does not work
        if not self.can_build(PLAIN_PROBE, NO_OPENMP):
            raise RuntimeError(
                "no working C compiler (install gcc or clang, and check the "
                "CC environment variable if it is set)")
        self.warn("no working OpenMP, building a single-threaded kernel")
        return NO_OPENMP

    def can_build(self, source, flags):
        """True if a small C program compiles and links with these flags."""
        with tempfile.TemporaryDirectory() as tmp:
            fname = os.path.join(tmp, 'probe.c')
            with open(fname, 'w') as f:
                f.write(source)
            try:
                objects = self.compiler.compile(
                    [fname], output_dir=tmp, include_dirs=flags['include'],
                    extra_postargs=flags['compile'])
                self.compiler.link_executable(
                    objects, 'probe', output_dir=tmp,
                    library_dirs=flags['library'],
                    extra_postargs=(flags['link'] + os.environ.get(
                        'LDFLAGS', '').split()))
            except Exception as exc:
                print(f"compiler check failed: {exc}")
                return False
        return True


setup(
    ext_modules=[
        Extension(
            "voxelcad._kernels." + os.path.basename(source)[:-len(".pyx")],
            [source],
            extra_compile_args=['-O3'],
            # Suppress NumPy 2.0 deprecation warnings
            define_macros=[('NPY_NO_DEPRECATED_API', 'NPY_1_7_API_VERSION')],
        )
        for source in sorted(glob.glob(os.path.join(KERNEL_DIR, "*.pyx")))
    ],
    cmdclass={'build_ext': BuildKernel},
)
