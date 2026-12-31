"""Struts that end in nothing are taken out; what reaches something, and a plate's corner, stay."""
# ci-group: resurface
import numpy as np

from loadpath.stubs import dead_ends


def _bar(g, a, b, r):
    a, b = np.array(a, float), np.array(b, float)
    t = np.clip(((g - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(g - a - t[..., None] * (b - a), axis=-1) <= r


def _frame():
    g = np.stack(np.meshgrid(np.arange(48), np.arange(15), np.arange(36), indexing="ij"), -1).astype(float)
    solid = _bar(g, (4, 7, 6), (44, 7, 6), 3) | _bar(g, (4, 7, 30), (44, 7, 30), 3)
    solid |= _bar(g, (4, 7, 6), (4, 7, 30), 3) | _bar(g, (44, 7, 6), (44, 7, 30), 3)
    held = np.zeros_like(solid)
    held[:3] = held[-3:] = True
    return g, solid, held


def test_a_drip_goes_and_the_frame_stays():
    g, frame, held = _frame()
    assert not dead_ends(frame, held).any()
    drip = _bar(g, (24, 7, 30), (24, 7, 15), 1.6) & ~frame
    gone = dead_ends(frame | drip, held)
    assert (gone & drip).sum() > 0.7 * drip.sum() and not (gone & frame).any()
    # with a load on its end it is a member, and a bump no longer than it is thick is left
    on = held | (_bar(g, (24, 7, 15), (24, 7, 14), 2))
    assert not dead_ends(frame | drip, on).any()
    assert not dead_ends(frame | _bar(g, (24, 7, 30), (24, 7, 26), 2), held).any()


def test_a_plate_keeps_its_corners():
    plate = np.zeros((40, 9, 40), bool)
    plate[4:36, 3:6, 4:36] = True
    held = np.zeros_like(plate)
    held[4:8, 3:6, 4:8] = True
    assert not dead_ends(plate, held).any()
