# cython: boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Decimation of a triangle mesh that keeps it closed.

Edges are collapsed in the order of the error they cost, by the quadrics of
Garland and Heckbert (1997).  An edge is only collapsed where that leaves every
other edge with the two triangles it has: the ends of the edge may have no
neighbour in common but the two points across from it, and no triangle may
appear twice.  So a mesh whose edges all have two triangles keeps that, and
neither pieces nor holes appear or vanish.  VTK's decimation has no such check
and leaves edges with four triangles where a part is thin or coarse.
"""
import numpy as np
from libc.stdlib cimport malloc, realloc, free
from libc.math cimport sqrt, fabs

ctypedef struct Edge:
    double cost
    int u, v            # the ends
    int at_u, at_v      # their versions when the cost was worked out

ctypedef struct Mesh:
    double *p           # points, 3 each
    double *q           # quadrics, 10 each
    int *f              # triangles, 3 corners each
    int *next           # the next corner at the same point, or -1
    int *first          # the first corner at a point
    int *version        # counts the changes of a point; -1: gone
    int *mark
    char *alive         # of triangles
    long n_faces        # alive
    int stamp
    Edge *heap
    long size, room
    int failed


cdef int push(Mesh *m, Edge e) noexcept nogil:
    cdef long i, up
    cdef Edge *more
    if m.size == m.room:
        more = <Edge *>realloc(m.heap, 2 * m.room * sizeof(Edge))
        if more == NULL:
            m.failed = 1
            return -1
        m.heap = more
        m.room *= 2
    i = m.size
    m.size += 1
    while i > 0:
        up = (i - 1) // 2
        if m.heap[up].cost <= e.cost:
            break
        m.heap[i] = m.heap[up]
        i = up
    m.heap[i] = e
    return 0


cdef Edge pop(Mesh *m) noexcept nogil:
    cdef Edge top = m.heap[0], last
    cdef long i = 0, down
    m.size -= 1
    last = m.heap[m.size]
    while True:
        down = 2 * i + 1
        if down >= m.size:
            break
        if down + 1 < m.size and m.heap[down + 1].cost < m.heap[down].cost:
            down += 1
        if m.heap[down].cost >= last.cost:
            break
        m.heap[i] = m.heap[down]
        i = down
    m.heap[i] = last
    return top


cdef inline double error_at(const double *q, double x, double y,
                            double z) noexcept nogil:
    return (q[0] * x * x + 2 * q[1] * x * y + 2 * q[2] * x * z + 2 * q[3] * x
            + q[4] * y * y + 2 * q[5] * y * z + 2 * q[6] * y
            + q[7] * z * z + 2 * q[8] * z + q[9])


cdef double best_place(Mesh *m, int u, int v, double *x) noexcept nogil:
    """The place for the one point that u and v become, and its error."""
    cdef double q[10]
    cdef double a, b, c, det, e, best, size
    cdef double *s = m.p + 3 * u
    cdef double *t = m.p + 3 * v
    cdef double tried[3][3]
    cdef int i, k
    for i in range(10):
        q[i] = m.q[10 * u + i] + m.q[10 * v + i]
    a = q[4] * q[7] - q[5] * q[5]
    b = q[2] * q[5] - q[1] * q[7]
    c = q[1] * q[5] - q[2] * q[4]
    det = q[0] * a + q[1] * b + q[2] * c
    size = q[0] + q[4] + q[7]
    if fabs(det) > 1e-10 * size * size * size:
        x[0] = -(a * q[3] + b * q[6] + c * q[8]) / det
        x[1] = -(b * q[3] + (q[0] * q[7] - q[2] * q[2]) * q[6]
                 + (q[1] * q[2] - q[0] * q[5]) * q[8]) / det
        x[2] = -(c * q[3] + (q[1] * q[2] - q[0] * q[5]) * q[6]
                 + (q[0] * q[4] - q[1] * q[1]) * q[8]) / det
        # Not far from the edge, or the two planes were nearly one
        a = b = 0
        for k in range(3):
            c = x[k] - 0.5 * (s[k] + t[k])
            a += c * c
            c = s[k] - t[k]
            b += c * c
        if a <= 4 * b:
            return error_at(q, x[0], x[1], x[2])
    for k in range(3):
        tried[0][k] = 0.5 * (s[k] + t[k])
        tried[1][k] = s[k]
        tried[2][k] = t[k]
    best = 0
    for i in range(3):
        e = error_at(q, tried[i][0], tried[i][1], tried[i][2])
        if i == 0 or e < best:
            best = e
            for k in range(3):
                x[k] = tried[i][k]
    return best


cdef inline int push_edge(Mesh *m, int u, int v) noexcept nogil:
    cdef Edge e
    cdef double x[3]
    e.u, e.v = u, v
    e.at_u, e.at_v = m.version[u], m.version[v]
    e.cost = best_place(m, u, v, x)
    return push(m, e)


cdef int turns(Mesh *m, int point, int other, const double *x, double cosine,
               double shape) noexcept nogil:
    """Whether a triangle at `point` without `other` turns over or becomes a
    needle when the point moves to x."""
    cdef int c = m.first[point], face, k
    cdef double old[3]
    cdef double new[3]
    cdef double *a
    cdef double *b
    cdef double *s = m.p + 3 * point
    cdef double ab[3]
    cdef double so[3]
    cdef double sn[3]
    cdef double dot, no, nn, lo, ln, was, now
    while c >= 0:
        face = c // 3
        if m.alive[face]:
            k = c % 3
            if m.f[3 * face + (k + 1) % 3] != other and \
                    m.f[3 * face + (k + 2) % 3] != other:
                a = m.p + 3 * m.f[3 * face + (k + 1) % 3]
                b = m.p + 3 * m.f[3 * face + (k + 2) % 3]
                lo = ln = 0
                for k in range(3):
                    ab[k] = b[k] - a[k]
                    so[k] = s[k] - a[k]
                    sn[k] = x[k] - a[k]
                    lo += so[k] * so[k] + (s[k] - b[k]) * (s[k] - b[k])
                    ln += sn[k] * sn[k] + (x[k] - b[k]) * (x[k] - b[k])
                dot = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2]
                lo += dot
                ln += dot
                old[0] = ab[1] * so[2] - ab[2] * so[1]
                old[1] = ab[2] * so[0] - ab[0] * so[2]
                old[2] = ab[0] * so[1] - ab[1] * so[0]
                new[0] = ab[1] * sn[2] - ab[2] * sn[1]
                new[1] = ab[2] * sn[0] - ab[0] * sn[2]
                new[2] = ab[0] * sn[1] - ab[1] * sn[0]
                dot = old[0] * new[0] + old[1] * new[1] + old[2] * new[2]
                no = sqrt(old[0]**2 + old[1]**2 + old[2]**2)
                nn = sqrt(new[0]**2 + new[1]**2 + new[2]**2)
                was = no / lo if lo > 0 else 0
                now = nn / ln if ln > 0 else 0
                if now < shape and now < was:
                    return 1
                # One that has no width yet has no side to turn from
                if was > 1e-9 and dot <= cosine * no * nn:
                    return 1
        c = m.next[c]
    return 0


cdef int may_collapse(Mesh *m, int u, int v, int *across) noexcept nogil:
    """Whether every edge still has two triangles once u and v are one."""
    cdef int c, face, k, a, b, shared = 0, common = 0
    cdef int first_u = 0, first_v = 0
    m.stamp += 2
    c = m.first[u]
    while c >= 0:
        face = c // 3
        if m.alive[face]:
            k = c % 3
            a = m.f[3 * face + (k + 1) % 3]
            b = m.f[3 * face + (k + 2) % 3]
            if a == v or b == v:
                if shared == 2:
                    return 0
                across[shared] = b if a == v else a
                shared += 1
            m.mark[a] = m.mark[b] = m.stamp
        c = m.next[c]
    if shared != 2 or across[0] == across[1]:
        return 0
    c = m.first[v]
    while c >= 0:
        face = c // 3
        if m.alive[face]:
            for k in range(3):
                a = m.f[3 * face + k]
                if a != u and a != v and m.mark[a] == m.stamp:
                    m.mark[a] = m.stamp + 1
                    common += 1
        c = m.next[c]
    if common != 2:
        return 0
    # Both with a triangle on the points across: it would be there twice
    return not (on_both(m, u, across) and on_both(m, v, across))


cdef int on_both(Mesh *m, int point, const int *across) noexcept nogil:
    cdef int c = m.first[point], face, k, n
    while c >= 0:
        face = c // 3
        if m.alive[face]:
            n = 0
            for k in range(3):
                n += (m.f[3 * face + k] == across[0]
                      or m.f[3 * face + k] == across[1])
            if n == 2:
                return 1
        c = m.next[c]
    return 0


cdef int collapse(Mesh *m, int u, int v, const double *x) noexcept nogil:
    """Move u to x, let it take the triangles of v, and drop the shared two."""
    cdef int c, after, face, k, w, n, kept = -1
    cdef int start[2]
    for k in range(3):
        m.p[3 * u + k] = x[k]
    for k in range(10):
        m.q[10 * u + k] += m.q[10 * v + k]
    start[0], start[1] = m.first[u], m.first[v]
    for n in range(2):
        c = start[n]
        while c >= 0:
            after = m.next[c]
            face = c // 3
            if m.alive[face]:
                w = v if n == 0 else u
                if m.f[3 * face] == w or m.f[3 * face + 1] == w \
                        or m.f[3 * face + 2] == w:
                    m.alive[face] = 0
                    m.n_faces -= 1
                else:
                    m.f[c] = u
                    m.next[c] = kept
                    kept = c
            c = after
    m.first[u] = kept
    m.first[v] = -1
    m.version[u] += 1
    m.version[v] = -1
    m.stamp += 2
    c = kept
    while c >= 0:
        face = c // 3
        for k in range(3):
            w = m.f[3 * face + k]
            if w != u and m.mark[w] != m.stamp:
                m.mark[w] = m.stamp
                if push_edge(m, u, w):
                    return -1
        c = m.next[c]
    return 0


cdef void run(Mesh *m, long n_all, long target) noexcept nogil:
    cdef long i, before
    cdef int k, a, b, level
    cdef int across[2]
    cdef double x[3]
    cdef Edge e
    cdef double cosine[2]
    cdef double shape[2]
    # Without needles first; stricter limits cost accuracy, since good
    # collapses are then passed over for worse ones
    cosine[0], cosine[1] = 0.2, 0.0
    shape[0], shape[1] = 0.002, 0.0
    level = 0
    while level < 2 and m.n_faces > target:
        before = m.n_faces
        m.size = 0
        for i in range(n_all):
            if m.alive[i]:
                for k in range(3):
                    a, b = m.f[3 * i + k], m.f[3 * i + (k + 1) % 3]
                    if a < b and push_edge(m, a, b):
                        return
        while m.size > 0 and m.n_faces > target:
            e = pop(m)
            if m.version[e.u] != e.at_u or m.version[e.v] != e.at_v \
                    or e.at_u < 0 or e.at_v < 0:
                continue
            if not may_collapse(m, e.u, e.v, across):
                continue
            best_place(m, e.u, e.v, x)
            if turns(m, e.u, e.v, x, cosine[level], shape[level]) or \
                    turns(m, e.v, e.u, x, cosine[level], shape[level]):
                continue
            if collapse(m, e.u, e.v, x):
                return
        # A refused edge can become free later: look again until few are
        if before - m.n_faces < 0.01 * before:
            level += 1


cdef void add_planes(Mesh *m, long n_all, double keep_shape) noexcept nogil:
    """Give each point the squared distances to the planes of its triangles,
    and a little of that to where it is, both by the area."""
    cdef long i
    cdef int k, j, r, c
    cdef double n[4]
    cdef double w
    cdef double *a
    cdef double *b
    cdef double *s
    cdef double *q
    for i in range(n_all):
        a = m.p + 3 * m.f[3 * i]
        b = m.p + 3 * m.f[3 * i + 1]
        s = m.p + 3 * m.f[3 * i + 2]
        n[0] = (b[1] - a[1]) * (s[2] - a[2]) - (b[2] - a[2]) * (s[1] - a[1])
        n[1] = (b[2] - a[2]) * (s[0] - a[0]) - (b[0] - a[0]) * (s[2] - a[2])
        n[2] = (b[0] - a[0]) * (s[1] - a[1]) - (b[1] - a[1]) * (s[0] - a[0])
        w = sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
        if w == 0:
            continue
        for k in range(3):
            n[k] /= w
        n[3] = -(n[0] * a[0] + n[1] * a[1] + n[2] * a[2])
        for k in range(3):
            q = m.q + 10 * m.f[3 * i + k]
            s = m.p + 3 * m.f[3 * i + k]
            j = 0
            for r in range(4):
                for c in range(r, 4):
                    q[j] += w * n[r] * n[c]
                    j += 1
            q[0] += keep_shape * w
            q[4] += keep_shape * w
            q[7] += keep_shape * w
            q[3] -= keep_shape * w * s[0]
            q[6] -= keep_shape * w * s[1]
            q[8] -= keep_shape * w * s[2]
            q[9] += keep_shape * w * (s[0] * s[0] + s[1] * s[1] + s[2] * s[2])


def collapse_edges(points, faces, long target, double keep_shape=1e-6):
    """Reduce a mesh whose edges all have two triangles to `target` triangles.

    points      (n, 3) floats
    faces       (m, 3) point numbers, each point used at most once per face
    keep_shape  weight of staying near the old points, against staying on the
                old planes: what decides where a surface is flat

    Returns (points, faces) as float64 and int32, without unused points.  More
    than `target` triangles come back when no further edge can go.
    """
    P = np.array(points, dtype=np.float64, order='C').reshape(-1, 3)
    # An int counts the numbers of the quadrics, and the corners
    if len(P) > (2**31 - 1) // 10 or len(faces) > (2**31 - 1) // 3:
        raise ValueError(f"a mesh of {len(P)} points and {len(faces)} "
                         f"triangles is too large for this kernel")
    F = np.array(faces, dtype=np.int32, order='C').reshape(-1, 3)
    cdef long n = len(P), n_all = len(F), i
    if n_all == 0 or n_all <= target:
        return P, F
    if F.min() < 0 or F.max() >= n:
        raise ValueError("faces name points that are not there")
    # In a box of about 1 around 0, so that the squares keep their digits
    middle = 0.5 * (P.min(axis=0) + P.max(axis=0))
    scale = float((P.max(axis=0) - P.min(axis=0)).max()) or 1.0
    P = (P - middle) / scale
    Q = np.zeros((n, 10))

    first = np.full(n, -1, dtype=np.int32)
    after = np.empty(3 * n_all, dtype=np.int32)
    version = np.zeros(n, dtype=np.int32)
    mark = np.zeros(n, dtype=np.int32)
    alive = np.ones(n_all, dtype=np.int8)
    cdef double[:, ::1] p_view = P, q_view = Q
    cdef int[:, ::1] f_view = F
    cdef int[::1] first_view = first, after_view = after
    cdef int[::1] version_view = version, mark_view = mark
    cdef signed char[::1] alive_view = alive
    cdef Mesh m
    cdef int corner, point
    m.p, m.q, m.f = &p_view[0, 0], &q_view[0, 0], &f_view[0, 0]
    m.first, m.next = &first_view[0], &after_view[0]
    m.version, m.mark = &version_view[0], &mark_view[0]
    m.alive = <char *>&alive_view[0]
    m.n_faces, m.stamp, m.failed = n_all, 0, 0
    m.size, m.room = 0, 2 * n_all + 16
    m.heap = <Edge *>malloc(m.room * sizeof(Edge))
    if m.heap == NULL:
        raise MemoryError()
    with nogil:
        for i in range(3 * n_all):
            corner = <int>i
            point = m.f[corner]
            m.next[corner] = m.first[point]
            m.first[point] = corner
        add_planes(&m, n_all, keep_shape)
        run(&m, n_all, target)
    free(m.heap)
    if m.failed:
        raise MemoryError()
    F = F[alive.astype(bool)]
    used = np.zeros(n, dtype=bool)
    used[F] = True
    number = np.cumsum(used, dtype=np.int32) - 1
    return P[used] * scale + middle, number[F].astype(np.int32)
