# VoxelCAD Documentation

## Designing Parts

| I want to | Page |
|-----------|------|
| Install it and make a first part | [Getting Started](user/getting-started.md) |
| Look up a shape, a lattice, or how to make text | [Geometry Catalog](user/geometry-catalog.md) |
| Cut, join, make a mold | [Boolean Operations](user/boolean-operations.md) |
| Move, turn, scale | [Transforms](user/transforms.md) |
| Make a wedge, a slot, a countersink, an extrusion | [Wedges, Slots and Screw Holes](user/wall-bracket.md) |
| Make a part hollow, with drain holes | [Hollowing a Part](user/hollowing.md) |
| Start from an STL file or an array | [Importing](user/importing.md) |
| Export: options, thin walls and gaps, fits, offsets, warnings | [Exporting](user/exporting.md) |
| Make the file smaller, add a texture, check that a mesh is closed | [Finishing a Mesh](user/finishing.md) |
| Know whether it can be printed or cast | [Manufacturing Checks](user/manufacturing-checks.md) |
| Choose a voxel size, save memory or time | [Performance Guide](user/performance-guide.md) |
| Understand a message or a wrong result | [Troubleshooting](user/troubleshooting.md) |

What the checks can miss: [in an export](user/exporting.md#what-the-checks-dont-see), [in wall thickness](user/manufacturing-checks.md#wall-thickness), [in a vendor's rules](user/manufacturing-checks.md#a-vendors-rules).

## Changing the Code

| I want to | Page |
|-----------|------|
| Add a shape | [Extension Guide](developer/extension-guide.md) |
| Run and write tests | [Testing](developer/testing-strategy.md) |
| Build the compiled kernels, or add one | [Build System](developer/build-system.md) |
| Know how a part is evaluated | [Evaluation](architecture/optimization-system.md) |
| Know how booleans are planned | [Query Planner](architecture/query-planner.md) |
| Read or write the packed voxels | [Storage Format](architecture/storage-format.md) |
| Know what takes memory, and why loops look as they do | [Memory Model](architecture/memory-model.md) |
| Think about a GPU backend, which does not exist yet | [GPU Design](architecture/gpu-design.md) |

How to send a change: [CONTRIBUTING.md](../CONTRIBUTING.md).
