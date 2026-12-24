"""Write a mesh to a 3MF file, the format slicers and print services read.

Beside an STL file it says that the numbers are millimetres, and its triangles
share their points, so nothing has to be sewn together again on reading.

A 3MF file is a zip of XML text.  Ten million triangles are normal here, and
that is 850 MB of text: it is made of whole blocks of rows with NumPy, never a
triangle at a time.
"""
import os
import warnings
import zipfile

import numpy as np

from voxelcad.mesh_repair import _edges, _said, _welded, closure_report

#: Rows of text made at a time
ROWS = 1 << 17

_CORE = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
_PACKAGE = 'http://schemas.openxmlformats.org/package/2006'
_XML = '<?xml version="1.0" encoding="UTF-8"?>\n'
_CONTENT_TYPES = (
    f'{_XML}<Types xmlns="{_PACKAGE}/content-types">'
    '<Default Extension="rels" ContentType='
    '"application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType='
    '"application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>')
_RELATIONSHIPS = (
    f'{_XML}<Relationships xmlns="{_PACKAGE}/relationships">'
    '<Relationship Target="/3D/3dmodel.model" Id="rel0" Type='
    '"http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>'
    '</Relationships>')
_HEAD = (f'{_XML}<model unit="millimeter" xml:lang="en-US" xmlns="{_CORE}">\n'
         '<metadata name="Application">VoxelCAD</metadata>\n<resources>\n')

#: The text of 0 to 9999, four digits each
_FOUR = np.array([f'{i:04d}' for i in range(10000)], dtype='S4').view(
    np.uint8).reshape(-1, 4)


def _decimals(values, places):
    """Numbers as text with this many decimals: a table of characters, one row
    each, and which of them count."""
    whole = np.rint(np.abs(values) * 10.0 ** places).astype(np.int64)
    digits = max(places + 1, len(str(int(whole.max(initial=0)))))
    groups = -(-digits // 4)
    text = np.empty((len(whole), 1 + 4 * groups + 1), dtype=np.uint8)
    rest = whole
    for g in range(groups, 0, -1):
        rest, four = np.divmod(rest, 10000)
        text[:, 4 * g - 3:4 * g + 1] = _FOUR[four]
    # No zeros in front, but one before the point
    used = np.searchsorted(10 ** np.arange(1, 19), whole, side='right') + 1
    first = 1 + 4 * groups - np.maximum(used, places + 1)
    if places:
        text[:, -places - 1:] = text[:, -places - 2:-1].copy()
        text[:, -places - 1] = ord('.')
    else:
        text = text[:, :-1]
    counts = np.arange(text.shape[1]) >= first[:, None]
    minus = np.flatnonzero((values < 0) & (whole > 0))
    text[minus, first[minus] - 1] = ord('-')
    counts[minus, first[minus] - 1] = True
    return text, counts


def _rows(between, columns):
    """The text of a table: the fixed parts, and between them its columns."""
    n = len(columns[0][0])
    text, counts = [], []
    for i, fixed in enumerate(between):
        text.append(np.broadcast_to(np.frombuffer(fixed, np.uint8),
                                    (n, len(fixed))))
        counts.append(np.broadcast_to(True, (n, len(fixed))))
        if i < len(columns):
            text.append(columns[i][0])
            counts.append(columns[i][1])
    return np.hstack(text)[np.hstack(counts)].tobytes()


def _places(values):
    """Decimals for the coordinates along one axis: steps of an eighth of what
    a float32 as large as the largest can tell apart, or finer."""
    largest = float(np.abs(values).max(initial=0))
    if largest == 0:
        return 0
    return int(np.clip(np.ceil(-np.log10(largest * 2.0 ** -27)), 0, 17))


def _write_table(f, table, between, places):
    for start in range(0, len(table), ROWS):
        block = table[start:start + ROWS]
        f.write(_rows(between, [_decimals(block[:, k], places[k])
                                for k in range(3)]))


def _write_model(f, points, faces):
    f.write(_HEAD.encode())
    if len(faces):
        f.write(b'<object id="1" type="model"><mesh>\n<vertices>\n')
        _write_table(f, points, [b'<vertex x="', b'" y="', b'" z="', b'"/>\n'],
                     [_places(points[:, k]) for k in range(3)])
        f.write(b'</vertices>\n<triangles>\n')
        _write_table(f, faces, [b'<triangle v1="', b'" v2="', b'" v3="',
                                b'"/>\n'], [0, 0, 0])
        f.write(b'</triangles>\n</mesh></object>\n')
    f.write(b'</resources>\n<build>')
    if len(faces):
        f.write(b'<item objectid="1"/>')
    f.write(b'</build>\n</model>\n')


def _closed(faces, n_points):
    return bool((_edges(faces, n_points)[1] == 2).all())


def _sharing_points(mesh):
    """The mesh to write and its triangles as point numbers; and, where points
    had to be merged with a tolerance, the closure_report."""
    mesh = mesh.triangulate()
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    if len(faces) == 0:
        return mesh, faces, None
    if not _closed(faces, mesh.n_points):
        return *_welded(mesh), closure_report(mesh)
    corners = np.asarray(mesh.points)[faces]
    if any((corners[:, k] == corners[:, k - 1]).all(axis=1).any()
           for k in range(3)):
        # Triangles without any width: method 'cdt' leaves some
        merged, fewer = _welded(mesh, tolerance=0.0)
        if len(fewer) and _closed(fewer, merged.n_points):
            return merged, fewer, None
    return mesh, faces, None


def save_3mf(mesh, filename):
    """Write a mesh to a 3MF file, in millimetres.

    A closed mesh whose triangles share their points is written as it is, less
    its triangles without any width.  In any other, points that nearly coincide
    are merged, as a mesh read from an STL file needs; far from the origin that
    takes detail.  All pieces go into one object: they keep their places, and a
    cavity stays a cavity, where an object of its own would be a solid.  A mesh
    without triangles gives a valid file with nothing in it.

    Warns when the mesh is not closed: the format asks for two triangles on
    every edge, and a slicer may refuse or repair it.

    Args:
        mesh: PyVista PolyData, in millimetres.
        filename: Where to write it. A file that is there is replaced.
    """
    if not np.isfinite(mesh.points).all():
        raise ValueError("Every point of a mesh to save must be finite; "
                         "this one has nan or infinite coordinates")
    mesh, faces, report = _sharing_points(mesh)
    if report is not None and not report['watertight']:
        warnings.warn(f"The mesh is not closed, and a slicer may refuse "
                      f"{os.fspath(filename)}: {_said(report)}", stacklevel=2)
    points = np.asarray(mesh.points, dtype=np.float64)

    # Level 1: 6 takes three times as long and saves a quarter
    with zipfile.ZipFile(filename, 'w', zipfile.ZIP_DEFLATED,
                         compresslevel=1) as z:
        # Opened by name an entry has no time of writing, and the same part
        # gives the same file; a ZipInfo would bring its own level, too
        with z.open('[Content_Types].xml', 'w') as f:
            f.write(_CONTENT_TYPES.encode())
        with z.open('_rels/.rels', 'w') as f:
            f.write(_RELATIONSHIPS.encode())
        with z.open('3D/3dmodel.model', 'w', force_zip64=True) as f:
            _write_model(f, points, faces)
