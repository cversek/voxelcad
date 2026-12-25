"""Checks written from the issue alone, before reading voxelcad.mfg."""
import numpy as np
import pytest

from voxelcad.mfg import (measure_wall_thickness, open_thin_walls,
                          plaster_flow_check, pore_stats)

EDGES = [(0.5, 0.7, 0.4), (1.0, 1.0, 3.0), (0.1, 0.1, 0.1),
         (0.333, 0.25, 0.4142)]


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("h", EDGES)
def test_wall_and_slot_of_the_same_width(h, axis, n):
    """A plate and the slot of its shape measure alike, whatever the edges."""
    width = n * h[axis]
    where = [slice(None)] * 3
    where[axis] = slice(6, 6 + n)
    plate = np.zeros((21, 21, 21), dtype=bool)
    plate[tuple(where)] = True
    assert measure_wall_thickness(plate, h).max() == pytest.approx(width)
    pores = pore_stats(~plate, np.ones_like(plate), h)
    assert pores['max'] == pytest.approx(width)
    kept, _ = open_thin_walls(plate, h, width)
    assert kept.sum() > 0.6 * plate.sum()
    assert not open_thin_walls(plate, h, 1.01 * width)[0].any()


@pytest.mark.parametrize("dia", [0.5, 1.0, 1.7, 2.5])
@pytest.mark.parametrize("seed", range(5))
def test_plaster_does_not_care_how_the_part_lies(seed, dia):
    """Turned with its voxel edges, or mirrored, a part traps the same void."""
    h = (0.5, 0.7, 0.4)
    solid = np.random.default_rng(seed).random((9, 9, 9)) < 0.3
    envelope = np.ones_like(solid)

    def trapped(s, edges):
        r = plaster_flow_check(s, envelope, edges, dia, return_map=True)
        assert not (r['trapped'] & s).any()
        assert r['trapped_pct'] == pytest.approx(
            100 * r['trapped'].sum() / (~s).sum())
        return r['trapped']

    want = trapped(solid, h)
    turned = trapped(solid.transpose(2, 0, 1), (h[2], h[0], h[1]))
    np.testing.assert_array_equal(turned, want.transpose(2, 0, 1))
    mirrored = trapped(solid[::-1, :, ::-1], h)
    np.testing.assert_array_equal(mirrored, want[::-1, :, ::-1])


@pytest.mark.parametrize("width", [3.0, 5.0, 8.0])
@pytest.mark.parametrize("direction", [(0, 0, 1), (0, 1, 1), (1, 1, 1),
                                       (1, 2, 3)])
def test_no_ball_wider_than_a_round_channel_gets_in(direction, width):
    """A round cavity of 16 in a block, with one round channel out of it."""
    axis = np.array(direction) / np.linalg.norm(direction)
    for shift in ((0.0, 0.0, 0.0), (0.31, -0.17, 0.44)):
        at = np.stack(np.indices((44,) * 3), -1) - 21.5 + np.array(shift)
        along, r2 = at @ axis, (at**2).sum(-1)
        across = np.sqrt(np.maximum(r2 - along**2, 0))
        block = np.zeros((44,) * 3, dtype=bool)
        block[2:-2, 2:-2, 2:-2] = True
        solid = block & (r2 > 64) & ~((across <= width / 2) & (along >= 0))
        wide = plaster_flow_check(solid, block, 1.0, width + 0.5)
        assert wide['trapped_pct'] > 50
        narrow = plaster_flow_check(solid, block, 1.0, width - 2)
        assert narrow['trapped_pct'] < 50
