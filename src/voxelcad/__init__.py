__version__ = "0.1.1.dev0"

#: Frame of exported and rendered meshes: "world" means vertices are in the model's own
#: coordinates (the grid origin is applied). Older releases wrote grid-local meshes and
#: did not define this name, so a consumer can test for it before compensating.
EXPORT_FRAME = "world"

from voxelcad.cube import Cube
from voxelcad.sphere import Sphere
from voxelcad.cylinder import Cylinder
from voxelcad.gyroid_cube import GyroidCube
from voxelcad.voxel_model import VoxelModel, union_all
from voxelcad.mesh_check import (ClosedGapWarning, ExportReport,
                                 ThinWallWarning)

import voxelcad.environment as ENV