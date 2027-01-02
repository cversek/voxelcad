# VoxelCAD

Voxel-based 3D modeling in Python. Design with boolean operations, export to STL for 3D printing.

VoxelCAD stores a part as filled and empty voxels, not as a surface. Gyroids, lattices and other shapes given by a formula combine as easily as a cube and a ball, and there are no meshes to merge or repair. A smooth surface is drawn when you export.

## Gallery

| Sphere | Gyroid Cube | Gyroid & Cylinder | Cube - Sphere |
|--------|-------------|-------------------|---------------|
| ![](images/sphere_256.png) | ![](images/gyroid_cube_256.png) | ![](images/gyroid_and_cylinder_256.png) | ![](images/cube_minus_sphere_256.png) |

## Quick Start

<img src="images/ice_cream_transforms_256.png" alt="ice cream cone with CSG transforms" width="600"/>

```python
from voxelcad import Sphere, Cylinder, GyroidCube, ENV

ENV.voxel_size = 0.05  # for all parts below; the default is 0.01

sphere = Sphere(r=3)
gyroid = GyroidCube(size=6, center=True)
scoop = sphere & gyroid      # only where both are

cone = Cylinder(h=8, r1=0, r2=3, center=True)
scoop_up = scoop.translate([0, 0, 4])
ice_cream = cone | scoop_up  # either

ice_cream.plot()
ice_cream.export("ice_cream.stl")
```

The notebook [ice_cream_cone_demo.ipynb](examples/ice_cream_cone_demo.ipynb) goes through it step by step.

## What It Does

| | |
|---|---|
| [Shapes](docs/user/geometry-catalog.md) | Sphere, box, cylinder, cone, three kinds of gyroid lattice, text; any [closed mesh](docs/user/importing.md) from STL, PLY, OBJ or 3MF |
| [Booleans](docs/user/boolean-operations.md) | `\|` union, `&` intersection, `-` difference, `^` exclusive or, `~` the rest of the box |
| [Transforms](docs/user/transforms.md) | Move, turn, scale. Shapes are evaluated in their final place, so nothing gets coarser |
| [Export](docs/user/exporting.md) | Smooth, closed meshes as STL or 3MF; [flat faces and sharp edges](docs/user/exporting.md#exact-faces) with `exact=True`; warnings for most thin walls and gaps that get lost |
| [Finishing](docs/user/finishing.md) | Fewer triangles down to a file size, surface texture |
| [Hollowing](docs/user/hollowing.md) | An even shell, with drain holes |
| [Manufacturing checks](docs/user/manufacturing-checks.md) | Wall thickness, plaster flow, pore sizes, a print service's rules |

Shapes are computed by compiled, multi-threaded code, and a voxel takes one bit: a grid of 1024^3 is 128 MB. See the [Performance Guide](docs/user/performance-guide.md).

A part takes two lines:

```python
from voxelcad import GyroidCube, Cylinder

part = GyroidCube(10, voxel_size=0.05, center=True, lattice_param=0.5, thresh1=-0.3, thresh2=0.3) & Cylinder(h=5, r=5, voxel_size=0.05, center=True)
part.export("model.stl")
```

Here is such a part, printed on a Formlabs Form 3 in Flexible 80A resin. It is light, soft and springy.

<img src="images/gyroid_cylinder_3d_print_form3_flexible80A.jpg" alt="3d printed gyroid cylinder" width="512"/>

## Performance

Compiled code evaluates a shape and packs its voxels in one pass, on all cores.

| Operation | NumPy | Compiled, parallel | Speedup |
|-----------|-------|--------------------|---------|
| Resample, nearest neighbor | 160 ms | 4.2 ms | 38x |
| CSG boolean, same grid | 8.7 ms | 3.1 ms | 2.8x |

Measured on an Apple M3 Max (12 performance cores, 36 GB RAM) in February 2026, with a development version before 0.1.0 (commit `eb5005a`), on the parts of the ice cream notebook. What larger parts take is in the [Performance Guide](docs/user/performance-guide.md); `make benchmark` measures your machine.

## Installation

```bash
pip install git+https://github.com/cversek/voxelcad
```

This compiles the Cython kernel, so it needs a C compiler and the Python headers (Debian and Ubuntu: `apt install gcc python3-dev`; macOS: `xcode-select --install`, and `brew install libomp` for multi-threading). pip fetches everything else, Cython included. There are no prebuilt wheels yet.

Check that the kernel is there:

```bash
python -c "import voxelcad; print(voxelcad.ENV.kernel_status())"
```

If it could not be compiled, the install still succeeds, and importing VoxelCAD warns with the reason and the command that builds it. Until then rendering is slow and the default export raises an error. See [Troubleshooting](docs/user/troubleshooting.md#the-compiled-kernel-is-missing).

To work on VoxelCAD itself:

```bash
git clone https://github.com/cversek/voxelcad && cd voxelcad
pip install -e ".[dev]"
python setup.py build_ext --inplace   # again after each change to a .pyx file
```

**Requirements**: Python 3.9+. NumPy, SciPy, PyVista, matplotlib and psutil are installed along with it.

## Documentation

Begin with [Getting Started](docs/user/getting-started.md). The [documentation index](docs/README.md) lists every page and says where to find what, for those who design parts and for those who change the code. [Examples](examples/README.md) and the [changelog](CHANGELOG.md) are here too.

## Authors and acknowledgment

Craig Wm. Versek <cversek@gmail.com>

## License

MIT
