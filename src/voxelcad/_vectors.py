"""Vectors in the last axis of an array, as the mesh modules use them."""
import numpy as np


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def unit(a):
    """The vectors at length 1; one of length 0 stays as it is."""
    length = np.sqrt(dot(a, a))[..., None]
    return np.divide(a, length, out=np.zeros_like(a), where=length > 0)


def face_normals(points, faces):
    """Normals of the triangles, twice as long as their area."""
    a, b, c = (points[faces[:, k]] for k in range(3))
    return np.cross(b - a, c - a)
