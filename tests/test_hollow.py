"""hollow(): the wall, the cavities and the holes.

Checked against slow versions that share no code with voxelcad.hollowing: the
gap between every two cubes, and a flood that rises from outside.
"""
import heapq

import numpy as np
import pytest

import voxelcad._kernels as kernels
from voxelcad import Cube, Cylinder, Sphere, VoxelModel, hollow

SIZES = [(1, 1, 1), (1, 1, 2), (2, 1, 1), (2, 3, 5)]
SIDES = [(i, s) for i in range(3) for s in (-1, 1)]


# --- slow references --------------------------------------------------------

def ref_deep(V, h, wall):
    """Voxels whose cube is at least `wall` from every empty cube."""
    empty = np.argwhere(~np.pad(V, 1))
    deep = np.zeros_like(V)
    for at in np.argwhere(V):
        gaps = np.maximum(np.abs(empty - at - 1) - 1, 0) * h
        deep[tuple(at)] = (gaps**2).sum(axis=1).min() >= wall**2 - 1e-9
    return deep


def ref_standing(solid, down):
    """Empty voxels that liquid can't leave: every way out climbs."""
    axis, sign = 'xyz'.index(down[1]), 1 if down[0] == '-' else -1
    V = np.pad(solid, 1)
    V = np.moveaxis(V, axis, 0)[::sign]
    level = np.full(V.shape, 10**6)
    level[0, 0, 0] = 0
    todo = [(0, (0, 0, 0))]
    while todo:
        top, at = heapq.heappop(todo)
        if top > level[at]:
            continue
        for axis2, step in SIDES:
            to = list(at)
            to[axis2] += step
            to = tuple(to)
            if not 0 <= to[axis2] < V.shape[axis2] or V[to]:
                continue
            if max(top, to[0]) < level[to]:
                level[to] = max(top, to[0])
                heapq.heappush(todo, (level[to], to))
    heights = np.arange(V.shape[0])[:, None, None]
    stands = ~V & (level > heights)
    return np.moveaxis(stands[::sign], 0, axis)[1:-1, 1:-1, 1:-1]


def pieces(V):
    from scipy.ndimage import label
    return label(V)[1]


def lumps(seed, n=22):
    """A random part: boxes and balls, joined and cut, with closed hollows."""
    rng = np.random.default_rng(seed)
    at = np.indices((n,) * 3)
    V = np.zeros((n,) * 3, dtype=bool)
    for k in range(7):
        middle = rng.uniform(4, n - 4, 3)
        far = np.abs(at - middle[:, None, None, None])
        if rng.random() < 0.5:
            shape = (far < rng.uniform(3, 9, 3)[:, None, None, None]).all(axis=0)
        else:
            shape = (far**2).sum(axis=0) < rng.uniform(3, 9)**2
        if k in (3, 5) and rng.random() < 0.7:
            V &= ~shape
        else:
            V |= shape
    return V


# --- random parts -----------------------------------------------------------

@pytest.mark.parametrize('seed', range(8))
def test_exactly_what_is_deep_enough_goes(seed):
    """With any voxels, and with balls so small that they get everywhere."""
    from scipy.ndimage import binary_fill_holes
    V = binary_fill_holes(lumps(seed, 14))
    h = SIZES[seed % 4]
    wall = [1, 2, 1.5, 3][seed // 2 % 4]
    got, stats = hollow(V, wall, None, min_cavity=0.01, voxel_size=h)
    gone = V & ~got
    assert not (got & ~V).any()
    want = ref_deep(V, np.array(h, float), wall)
    assert np.array_equal(gone, want)
    assert stats['saved_fraction'] == pytest.approx(gone.sum() / V.sum())


@pytest.mark.filterwarnings('ignore:A hole takes off')
@pytest.mark.parametrize('seed', range(24))
def test_nothing_stands_in_a_random_part(seed):
    """Every cavity runs empty, but for puddles, and the part stays whole."""
    from scipy.ndimage import binary_fill_holes, label
    V = lumps(100 + seed)
    down = ['-z', '+z', '-x', '+x', '-y', '+y'][seed % 6]
    h = [(1, 1, 1), (1, 1, 0.7), (0.5, 1, 1)][seed % 3]
    closed, _ = hollow(V, 1, None, min_cavity=5, voxel_size=h)
    got, stats = hollow(V, 1, 3, down=down, min_cavity=5, voxel_size=h)
    cavity = V & ~closed
    if not cavity.any():
        assert np.array_equal(got, V) and stats['cavities'] == 0
        return
    assert pieces(got) == pieces(V)
    assert not (got & ~closed).any()
    rooms, _ = label(cavity | (binary_fill_holes(V) & ~V))
    rooms = np.isin(rooms, np.unique(rooms[cavity])) & (rooms > 0)
    assert stats['left_fraction'] == pytest.approx(
        (ref_standing(got, down) & rooms).sum() / rooms.sum())
    assert stats['left_fraction'] < 0.05
    # Nothing but the cavities and straight drillings is gone
    drilled = np.argwhere(closed & ~got) + 0.5
    axis = 'xyz'.index(down[1])
    aside = np.min([np.linalg.norm(np.delete(
        drilled * h - hole['at'], axis, axis=1), axis=1)
        for hole in stats['holes']], axis=0)
    assert len(drilled) and aside.max() <= 1.5 + max(h) / 2


# --- known parts ------------------------------------------------------------

def cut(part, **kw):
    hollowed, stats = hollow(part, **kw)
    return hollowed._unpack_volume(), stats


def volume(model):
    V = model._unpack_volume()
    return V.sum() * np.prod(model.grid.voxel_size_vector.astype(float))


@pytest.mark.parametrize('voxel_size', [0.5, (0.5, 0.5, 1)])
def test_a_box_gets_the_wall_asked_for(voxel_size):
    box = Cube([20, 16, 12], voxel_size=voxel_size)
    hollowed, stats = hollow(box, 2, None, min_cavity=0.1)
    assert isinstance(hollowed, VoxelModel)
    assert volume(hollowed) == pytest.approx(20*16*12 - 16*12*8)
    assert stats == {'saved_fraction': pytest.approx(16*12*8 / (20*16*12)),
                     'cavities': 1, 'holes': [], 'left_fraction': 1.0}
    assert volume(box) == pytest.approx(20*16*12)       # untouched


@pytest.mark.parametrize('wall, want', [(2, 2), (1.9, 2), (2.1, 2.5)])
def test_a_wall_between_two_voxel_sizes_is_the_thicker(wall, want):
    hollowed, _ = hollow(Cube(20, voxel_size=0.5), wall, None, min_cavity=0.1)
    assert volume(hollowed) == pytest.approx(20**3 - (20 - 2*want)**3)


def test_a_wall_of_whole_voxels_with_a_size_that_is_not():
    """10.1 mm of voxels of 0.5 makes 21 a little smaller: a wall of 2 is
    still four of them."""
    V, _ = cut(Cube(10.1, voxel_size=0.5), wall=2, drain_dia=None,
               min_cavity=0.1)
    middle = V[V.shape[0] // 2, V.shape[1] // 2]
    assert np.flatnonzero(np.diff(middle.astype(int))).tolist() == [
        0, 4, 17, 21]


@pytest.mark.parametrize('turn', [(20, 35, 0), (45, 0, 0), (45, 35.3, 10)])
@pytest.mark.parametrize('voxel_size', [0.25, (0.2, 0.2, 0.4)])
def test_a_slanted_wall_is_never_thinner_and_hardly_thicker(turn, voxel_size):
    box = Cube([14, 12, 10], center=True, voxel_size=voxel_size)
    for axis, angle in zip('xyz', turn):
        box = getattr(box, 'rotate_' + axis)(angle)
    hollowed, _ = hollow(box, 1.5, None, min_cavity=0.1)
    cavity = box._unpack_volume() & ~hollowed._unpack_volume()
    h = box.grid.voxel_size_vector.astype(float)
    at = (np.argwhere(cavity) + 0.5) * h + box.grid.box()[0]
    for axis, angle in reversed(list(zip('xyz', turn))):
        i, j = [k for k in range(3) if k != 'xyz'.index(axis)]
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        if axis == 'y':
            s = -s
        at[:, i], at[:, j] = c*at[:, i] + s*at[:, j], c*at[:, j] - s*at[:, i]
    reach = np.abs(at).max(axis=0)          # of the middles of the voxels
    # The middle of the last voxel is half a voxel or more inside the cavity
    assert (reach <= np.array([7, 6, 5]) - 1.5).all()
    assert (reach >= np.array([7, 6, 5]) - 1.5 - 1.8 * h.max()).all()


def test_a_ball_saves_what_it_should_and_drains_at_both_ends():
    ball = Sphere(10, voxel_size=0.25)
    hollowed, stats = hollow(ball, 2, 3)
    assert stats['cavities'] == 1 and stats['left_fraction'] == 0
    assert stats['saved_fraction'] == pytest.approx(
        0.78**3, abs=0.03)          # a wall of 2 to 2.25, and the holes
    drain, vent = stats['holes']
    assert (drain['kind'], vent['kind']) == ('drain', 'vent')
    assert drain['at'] == pytest.approx([0, 0, -10], abs=0.3)
    assert vent['at'] == pytest.approx([0, 0, 10], abs=0.3)
    assert drain['length'] == pytest.approx(2.3, abs=0.3)
    # A rod of the diameter passes through both, a wider one does not
    V = hollowed._unpack_volume()
    for r, free in ((1.3, True), (1.8, False)):
        rod = Cylinder(h=30, r=r, center=True, voxel_size=0.25)
        rod = np.unpackbits(rod.render_on_grid(ball.grid))[:V.size].reshape(
            V.shape, order='F').astype(bool)
        assert (V & rod).any() != free


@pytest.mark.parametrize('down', ['-z', '+z', '-x', '+x', '-y', '+y'])
def test_down_is_where_the_drain_comes_out(down):
    """An L, so that no two directions look alike."""
    part = (Cube([20, 12, 12], voxel_size=0.5)
            | Cube([12, 12, 26], voxel_size=0.5)).translate([5, -3, 40])
    _, stats = hollow(part, 2, 3, down=down)
    axis, far = 'xyz'.index(down[1]), down[0] == '+'
    ends = [(5, 25), (-3, 9), (40, 66)][axis]
    drains = [o for o in stats['holes'] if o['kind'] == 'drain']
    vents = [o for o in stats['holes'] if o['kind'] == 'vent']
    assert len(vents) == 1 and len(drains) == 1
    assert drains[0]['at'][axis] == pytest.approx(ends[far], abs=0.01)
    assert vents[0]['at'][axis] == pytest.approx(
        ends[not far] if down != '+z' else 40, abs=0.01)
    assert drains[0]['length'] == vents[0]['length'] == pytest.approx(2)


def test_an_arch_gets_a_drain_in_each_foot():
    arch = (Cube([30, 10, 22], voxel_size=0.5)
            - Cube([10, 20, 12], voxel_size=0.5).translate([10, -5, -1]))
    _, stats = hollow(arch, 2, 3)
    feet = sorted(o['at'][0] for o in stats['holes'] if o['kind'] == 'drain')
    assert feet == pytest.approx([5, 25], abs=0.3)
    assert stats['cavities'] == 1 and stats['left_fraction'] == 0
    # Upside down it is a trough, with one
    _, stats = hollow(arch, 2, 3, down='+z')
    assert [o['kind'] for o in stats['holes']].count('drain') == 1


def test_a_hole_ends_at_the_first_open_space():
    """Two boxes on a post: the upper one drains into the gap, and the lower
    one is not drilled from above."""
    part = (Cube([16, 16, 10], center=True, voxel_size=0.5)
            | Cube([16, 16, 10], center=True, voxel_size=0.5).translate(
                [0, 0, 16])
            | Cube([4, 4, 16], center=True, voxel_size=0.5).translate(
                [0, 0, 8]))
    V, stats = cut(part, wall=2, drain_dia=3)
    assert stats['cavities'] == 2
    assert [round(o['at'][2], 2) for o in stats['holes']] == [-5, 5, 11, 21]
    assert all(o['length'] == pytest.approx(2) for o in stats['holes'])
    # The post is whole: the holes beside it are the short ones
    post = np.s_[14:20, 14:20, 22:32]
    assert V[post].all()


def test_a_hollow_that_is_there_becomes_part_of_the_cavity():
    """No second skin round it, loose inside."""
    ball = (Sphere(10, voxel_size=0.5) - Sphere(3, voxel_size=0.5))
    V, stats = cut(ball, wall=2, drain_dia=None)
    solid, _ = cut(Sphere(10, voxel_size=0.5), wall=2, drain_dia=None)
    assert pieces(V) == 1 and stats['cavities'] == 1
    assert V.sum() == solid.sum()


@pytest.mark.parametrize('drain_dia', [None, 3])
def test_what_is_too_thin_comes_back_as_it_was(drain_dia):
    plate = Cube([20, 20, 4], voxel_size=0.5)
    V, stats = cut(plate, wall=2, drain_dia=drain_dia)
    assert np.array_equal(V, plate._unpack_volume())
    assert stats == {'saved_fraction': 0, 'cavities': 0, 'holes': [],
                     'left_fraction': 0}


def test_an_empty_array():
    V, stats = hollow(np.zeros((5, 5, 5), bool), 1, 3, voxel_size=1)
    assert not V.any() and stats['cavities'] == 0


def test_min_cavity_keeps_cracks_solid():
    """A cavity of 2 mm beside one of 12."""
    part = (Cube([16, 16, 16], voxel_size=0.5)
            | Cube([30, 16, 6], voxel_size=0.5))
    flat = np.s_[40:54, 10:24]
    everything, _ = cut(part, wall=2, drain_dia=None, min_cavity=0.1)
    assert not everything[flat].all()
    wide, _ = cut(part, wall=2, drain_dia=None, min_cavity=4)
    solid = part._unpack_volume()
    assert np.array_equal(wide[flat], solid[flat]) and wide.sum() < solid.sum()


def test_a_neck_that_the_drill_cuts_through_is_told():
    """A bulb on a stem as thin as the drill."""
    bulb = (Sphere(8, voxel_size=0.5)
            | Cylinder(h=14, r=1.5, voxel_size=0.5).translate([0, 0, -20])
            | Cube([10, 10, 3], center=True, voxel_size=0.5).translate(
                [0, 0, -20]))
    with pytest.warns(UserWarning, match="into pieces"):
        V, _ = cut(bulb, wall=1, drain_dia=10)


def test_loose_crumbs_are_taken_out():
    """Parts where the drill, or the cavity alone, once left some."""
    for seed, drain_dia in ((275, 3.0), (457, 3.0), (3472, None),
                            (4242, None)):
        rng = np.random.default_rng(seed)
        V = lumps(seed, int(rng.integers(18, 34)))
        got, _ = hollow(V, 1, drain_dia, min_cavity=4, voxel_size=1)
        assert pieces(got) == pieces(V)


# --- the rest ---------------------------------------------------------------

def test_model_and_array_give_the_same():
    part = Sphere(8, voxel_size=0.5).translate([30, 0, -7])
    V, stats = cut(part, wall=1.5, drain_dia=3, down='+x')
    W, other = hollow(part._unpack_volume(), 1.5, 3, down='+x',
                      voxel_size=part.grid.voxel_size_vector)
    assert np.array_equal(V, W)
    for a, b in zip(stats['holes'], other['holes']):
        assert a['at'] == pytest.approx(
            (np.array(b['at']) + part.grid.box()[0]).tolist())
    assert stats['left_fraction'] == other['left_fraction']


def test_without_the_kernel_it_says_the_same(monkeypatch):
    V = lumps(104, 32)
    want, stats = hollow(V, 1, 3, voxel_size=(1, 1, 0.5))
    assert stats['cavities']
    monkeypatch.setattr(kernels, 'lowest_along_axis', None)
    got, other = hollow(V, 1, 3, voxel_size=(1, 1, 0.5))
    assert np.array_equal(got, want) and other == stats


def test_the_exported_mesh_is_closed_and_one_piece(tmp_path):
    import pyvista as pv
    from voxelcad.mesh_repair import closure_report
    hollowed, _ = hollow(Cube(20, voxel_size=0.25), 2, 3)
    hollowed.export(str(tmp_path / 'a.stl'), mc_stride=1)
    mesh = pv.read(tmp_path / 'a.stl')
    assert closure_report(mesh)['watertight']
    assert mesh.volume == pytest.approx(volume(hollowed), rel=0.01)
    assert mesh.connectivity()['RegionId'].max() == 0


@pytest.mark.parametrize('change, message', [
    (dict(down='z'), "down must be one of"),
    (dict(down=2), "down must be one of"),
    (dict(down=['-z']), "down must be one of"),
    (dict(wall=0), "wall must be positive"),
    (dict(wall=-1), "wall must be positive"),
    (dict(drain_dia=0), "drain_dia must be positive"),
    (dict(min_cavity=-2), "min_cavity must be positive"),
    (dict(drain_dia=1.4), "less than 3 voxels of 0.5 mm"),
    (dict(voxel_size=1), "not the voxel size of part")])
def test_bad_input(change, message):
    with pytest.raises(ValueError, match=message):
        hollow(**{**dict(part=Cube(10, voxel_size=0.5), wall=1, drain_dia=2),
                  **change})


# --- found by a first-time user ---------------------------------------------

def spread(V):
    """Columns with anything in them, and the highest and lowest filled."""
    at = np.argwhere(V)
    return at.min(axis=0).tolist(), at.max(axis=0).tolist()


@pytest.mark.parametrize('closed', [np.s_[30:50, 30:50, 2:6],
                                    np.s_[20:60, 20:60, 74:77],
                                    np.s_[2:7, 20:60, 20:60]],
                         ids=['floor', 'roof', 'side'])
def test_no_hole_ends_in_a_closed_hollow_and_it_has_a_wall(closed):
    V = np.ones((80, 80, 80), dtype=bool)
    V[closed] = False
    shell, _ = hollow(V, 2, None, voxel_size=0.25)
    cavity = V & ~shell
    assert cavity.any()
    for axis in range(3):           # eight voxels to each side of the hollow
        near = list(closed)
        near[axis] = slice(max(0, near[axis].start - 8), near[axis].stop + 8)
        assert not cavity[tuple(near)].any()
    got, stats = hollow(V, 2, 3, voxel_size=0.25)
    assert stats['left_fraction'] == 0
    assert sorted(o['at'][2] for o in stats['holes']) == [0, 20]


def test_a_bowl_counts_as_open():
    """A hollow rim round a bowl: liquid that is out of the part is out."""
    bowl = (Cube([30, 30, 8], voxel_size=0.5)
            - Cube([24, 24, 9], voxel_size=0.5).translate([3, 3, 2]))
    bridge = Cube([30, 8, 8], voxel_size=0.5).translate([0, 11, 8])
    part = bowl | bridge
    V, stats = cut(part, wall=1.5, drain_dia=2)
    assert stats['cavities'] == 1 and stats['left_fraction'] == 0
    assert V[:, :, 2].sum() == part._unpack_volume()[:, :, 2].sum()


@pytest.mark.parametrize('down', ['-z', '+z'])
@pytest.mark.parametrize('r', [0.8, 1.2, 1.4, 1.5])
def test_a_hole_goes_beside_a_spike(down, r):
    part = (Sphere(12, voxel_size=0.5)
            | Cylinder(h=6, r=r, voxel_size=0.5).translate([0, 0, 11]))
    V, stats = cut(part, wall=2, drain_dia=3, down=down)
    solid = part._unpack_volume()
    assert spread(V) == spread(solid)
    assert V[:, :, -11:].sum() > 0.97 * solid[:, :, -11:].sum()
    assert max(o['length'] for o in stats['holes']) <= 4
    assert stats['left_fraction'] < 0.03


@pytest.mark.parametrize('wall, drain_dia', [(2, 3), (3, 3), (3, 2)])
def test_a_hole_goes_beside_the_stem_and_keeps_the_foot(wall, drain_dia):
    part = (Sphere(10, voxel_size=0.25)
            | Cylinder(h=6, r=1.4, voxel_size=0.25).translate([0, 0, -15.5])
            | Cylinder(h=1, r=2.8, voxel_size=0.25).translate([0, 0, -16]))
    V, stats = cut(part, wall=wall, drain_dia=drain_dia)
    below = np.s_[:, :, :24]                # all but the ball
    assert V[below].sum() > 0.97 * part._unpack_volume()[below].sum()
    assert stats['left_fraction'] < 0.03


def test_the_tip_of_a_cone_stays():
    cone = Cylinder(h=30, r1=15, r2=0, voxel_size=0.5)
    V, _ = cut(cone, wall=2, drain_dia=3)
    assert spread(V) == spread(cone._unpack_volume())


def test_what_has_to_come_off_is_told():
    """A pyramid of steps, each narrower than the drill is from its edge."""
    with pytest.warns(UserWarning, match="takes off something"):
        part = (Cube([7, 7, 7], center=True, voxel_size=0.5)
                | Cylinder(h=9, r=1.4, center=True, voxel_size=0.5).translate(
                    [0, 0, 4]))
        cut(part, wall=1, drain_dia=4)


@pytest.mark.parametrize('drain_dia, voxels', [
    (1.5, 3), (1.99, 5), (2, 5), (2.5, 5), (2.9, 7)])
def test_a_hole_is_never_narrower_than_asked(drain_dia, voxels):
    V, stats = cut(Cube(20, center=True, voxel_size=0.5), wall=2,
                   drain_dia=drain_dia)
    layer = ~V[1:-1, 1:-1, 1]
    assert layer.any(axis=0).sum() == layer.any(axis=1).sum() == voxels
    assert layer.sum() * 0.25 >= np.pi / 4 * drain_dia**2


@pytest.mark.parametrize('kw', [dict(wall=1e12, drain_dia=3),
                                dict(wall=1, drain_dia=1e6)])
def test_far_too_large(kw):
    V, stats = cut(Cube(20, voxel_size=0.5), **kw)
    assert V.sum() == 40**3 and stats['cavities'] == 0
