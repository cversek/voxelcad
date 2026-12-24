"""3MF files, the format slicers and print services read: write and read them.

Beside an STL file it says that the numbers are millimetres, and its triangles
share their points, so nothing has to be sewn together again on reading.

A 3MF file is a zip of XML text.  Ten million triangles are normal here, and
that is 850 MB of text: it is made of whole blocks of rows with NumPy, never a
triangle at a time.  Reading takes any file's order of attributes, and so a
little Python for each.
"""
import os
import warnings
import xml.etree.ElementTree as ET
import zipfile
from array import array
from xml.parsers import expat

import numpy as np

from voxelcad.mesh_repair import (_edges, _polydata, _said, _welded,
                                  closure_report)
from voxelcad.whole_file import whole_file

#: Rows of text made at a time
ROWS = 1 << 17
#: The units of the format
MILLIMETRES = {'micron': 1e-3, 'millimeter': 1.0, 'centimeter': 10.0,
               'inch': 25.4, 'foot': 304.8, 'meter': 1000.0}

_CORE = 'http://schemas.microsoft.com/3dmanufacturing/core/2015/02'
_MODEL = 'http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel'
_TRIANGLE, _VERTEX = _CORE + ' triangle', _CORE + ' vertex'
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


class _Reader:
    """Takes the elements of a model part as the XML parser meets them."""

    def __init__(self):
        self.unit = 'millimeter'
        self.objects = {}           # id: (points, triangles, components)
        self.items = []             # (object id, transform)
        self.points = self.faces = self.parts = None

    def start(self, tag, a):
        # The most frequent first: there can be millions
        if tag == _TRIANGLE:
            self.faces.extend((int(a['v1']), int(a['v2']), int(a['v3'])))
        elif tag == _VERTEX:
            self.points.extend((float(a['x']), float(a['y']), float(a['z'])))
        elif tag == _CORE + ' object':
            self.points, self.faces, self.parts = array('d'), array('q'), []
            self.objects[a['id']] = self.points, self.faces, self.parts
        elif tag == _CORE + ' component':
            self.parts.append((_named(a), a.get('transform')))
        elif tag == _CORE + ' item':
            self.items.append((_named(a), a.get('transform')))
        elif tag == _CORE + ' model':
            self.unit = a.get('unit', self.unit)


def _named(a):
    """The object that a component or item means.  One in another file of the
    package can have a number that is in use here as well."""
    path = next((a[name] for name in a if name.endswith(' path')), None)
    return a['objectid'] if path is None else f"{a['objectid']} of {path}"


def _moved(points, faces, transform):
    """Points are rows, and the last three numbers move them."""
    if transform is None:
        return points, faces
    m = np.array(transform.split(), dtype=float).reshape(4, 3)
    if np.linalg.det(m[:3]) < 0:
        faces = faces[:, ::-1]      # a mirror turns the surface inside out
    return points @ m[:3] + m[3], faces


def _gathered(objects, name, above=()):
    """The points and triangles of an object and of what it is made of."""
    if name in above:
        raise ValueError(f"object {name} contains itself")
    if name not in objects:
        raise ValueError(f"object {name} is not in the file's model part")
    points, faces, parts = objects[name]
    points = np.array(points, dtype=float).reshape(-1, 3)
    faces = np.array(faces, dtype=np.int64).reshape(-1, 3)
    if len(faces) and not 0 <= faces.min() <= faces.max() < len(points):
        raise ValueError(f"object {name} has a triangle at point "
                         f"{faces.max()}, and {len(points)} points")
    return _joined([(points, faces)] + [
        _moved(*_gathered(objects, part, above + (name,)), transform)
        for part, transform in parts])


def _joined(pieces):
    start = np.cumsum([0] + [len(points) for points, _ in pieces])
    return (np.vstack([np.empty((0, 3))] + [p for p, _ in pieces]),
            np.vstack([np.empty((0, 3), np.int64)]
                      + [f + n for (_, f), n in zip(pieces, start)]))


def read_3mf(filename):
    """Read the parts a 3MF file builds, as one mesh in millimetres.

    Units, transforms and components are applied.  Colors, materials and what
    extensions of the format add are passed over; a part that is kept in
    another file of the package is refused.

    Returns:
        PyVista PolyData; without triangles if the file builds nothing.
    """
    reader = _Reader()
    try:
        with zipfile.ZipFile(filename) as z:
            links = ET.fromstring(z.read('_rels/.rels'))
            target, = [link.get('Target') for link in links
                       if link.get('Type') == _MODEL]
            parser = expat.ParserCreate(namespace_separator=' ')
            parser.StartElementHandler = reader.start
            with z.open(target.lstrip('/')) as f:
                parser.ParseFile(f)
    except (zipfile.BadZipFile, KeyError, ET.ParseError, expat.ExpatError,
            ValueError) as e:
        raise ValueError(f"{os.fspath(filename)} is not a 3MF file that can "
                         f"be read: {type(e).__name__}: {e}") from e
    if reader.unit not in MILLIMETRES:
        raise ValueError(f"{os.fspath(filename)} has the unit {reader.unit!r}, "
                         f"which the format does not know")
    try:
        points, faces = _joined([
            _moved(*_gathered(reader.objects, name), transform)
            for name, transform in reader.items])
    except ValueError as e:
        raise ValueError(f"{os.fspath(filename)}: {e}") from e
    return _polydata(points * MILLIMETRES[reader.unit], faces)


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
    with whole_file(filename) as name, zipfile.ZipFile(
            name, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        # Opened by name an entry has no time of writing, and the same part
        # gives the same file; a ZipInfo would bring its own level, too
        with z.open('[Content_Types].xml', 'w') as f:
            f.write(_CONTENT_TYPES.encode())
        with z.open('_rels/.rels', 'w') as f:
            f.write(_RELATIONSHIPS.encode())
        with z.open('3D/3dmodel.model', 'w', force_zip64=True) as f:
            _write_model(f, points, faces)
