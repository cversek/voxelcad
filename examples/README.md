# Examples

Run them from this folder. Each sets its own voxel size.

| Example | Shows | Run |
|---------|-------|-----|
| [hello_gyroid_sphere.py](hello_gyroid_sphere.py) | Start here: a gyroid cut to a ball, export, a second file with a tenth of the triangles | `python hello_gyroid_sphere.py` |
| [transforms_demo.py](transforms_demo.py) | Move, turn, scale, join | `python transforms_demo.py` |
| [multi_union_test.py](multi_union_test.py) | `union_all()` on a list of parts | `python -c "from multi_union_test import model; model.export('stack.stl')"` |
| [gyroid_sponge_disks.py](gyroid_sponge_disks.py) | Gyroid disks | `python -c "from gyroid_sponge_disks import model; model.export('disk.stl')"` |
| [gyroid_mold.py](gyroid_mold.py) | A mold of a part with several bodies | `python -c "from gyroid_mold import mold; mold.export('mold.stl', mc_stride=1)"` |
| [gyroid_electrode_support_plug_conn.py](gyroid_electrode_support_plug_conn.py) | A real part: cones, a lattice, dimensions as parameters | `python -c "from gyroid_electrode_support_plug_conn import model; model.export('plug.stl')"` |
| [gyroid_sponge.py](gyroid_sponge.py) | A large lattice, 1024 voxels a side: the file is 1.3 GB, the export takes about a minute | `python -c "from gyroid_sponge import model; model.export('sponge.stl')"` |
| [spectral_analysis_demo.py](spectral_analysis_demo.py) | What frequencies a shape has, and what the smoothing takes away | `python spectral_analysis_demo.py` |

Notebooks:

| Notebook | Shows |
|----------|-------|
| [ice_cream_cone_demo.ipynb](ice_cream_cone_demo.ipynb) | The whole way: shapes, booleans, transforms, plotting, timing |
| [hello_gyroid_sphere_spectral.ipynb](hello_gyroid_sphere_spectral.ipynb) | The frequencies of a gyroid ball, and the smoothing |
| [cdt_distance_field_demo.ipynb](cdt_distance_field_demo.ipynb) | The [distance field](../docs/user/exporting.md#cdt-distance-field) |

For a coarser and quicker result raise the voxel size; see [Resolution Selection](../docs/user/performance-guide.md#resolution-selection). For fine detail add `mc_stride=1`; see [Exporting](../docs/user/exporting.md#thin-walls-and-narrow-gaps).
