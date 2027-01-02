# ci-group: analysis
"""A part nothing holds, under loads that balance (balance.py): what its three points take, and a case that does not balance."""
import numpy as np
import pytest

pytest.importorskip("numba")
pytest.importorskip("pyamg")
trimesh = pytest.importorskip("trimesh")
from loadpath.spec import study_from_dict

BOX = {"type": "box", "min": [0, 0, 0], "max": [60, 24, 2]}
DISC = [{"shape": {"type": "sphere", "center": [30, 12, 0], "r": 3}}]


def line(x, fz):
    return {"shape": {"type": "box", "min": [x - 1, -1, -1], "max": [x + 1, 25, 3]}, "force": [0, 0, fz]}


def plate(held=None, loads=((1, 10), (16, -10), (44, -10), (59, 10))):
    """A 60 x 24 x 2 mm plate bent between its ends and two lines 15 mm in: 150 N mm all along the middle."""
    hold = {"supports": held} if held else {"inertiaRelief": {"balanced": True}}
    return study_from_dict({"name": "p", "material": "pa12", "process": "mjf", "minMember": 2.0, "designSpace": BOX, **hold,
                            "skin": {"thickness": 0.9, "of": BOX}, "resolution": {"pitch": 1.0}, "goal": {"safetyFactor": 1.5},
                            "loadCases": [{"name": "bent", "loads": [line(x, f) for x, f in loads]}]})


MESH = trimesh.creation.box(bounds=[BOX["min"], BOX["max"]])
# MPa: 6 M / (b t^2) at the face, read over half a ball of PA 12's 0.86 mm, whose middle is 3/8 of that under the face
BOOK = 6 * 150.0 / (24 * 2 ** 2) * (1 - 0.375 * 0.86 / 1.0)


def test_tetrahedra_read_the_plate_and_not_what_holds_it(monkeypatch):
    """Held on a 6 mm disc, as an enclosure's rest face was, the plate reads its stress at the disc's edge."""
    from loadpath import crosscheck as cc
    taken, real = [], cc._solve

    def listen(nodes, conn, E, nu, fixed, springs, loads, nv, edges, *a, **k):
        us = real(nodes, conn, E, nu, fixed, springs, loads, nv, edges, *a, **k)
        held = np.unique(np.nonzero(fixed)[0] // 3)
        el = conn[np.isin(conn, held).any(1)]
        d = (3 * el[:, :, None] + np.arange(3)).reshape(len(el), -1)
        ku = np.zeros(3 * len(nodes))
        np.add.at(ku, d.ravel(), np.einsum("eij,ej->ei", cc._element_matrices(nodes, el, cc._elastic(E, nu)), np.ravel(us[0])[d]).ravel())
        f = np.zeros_like(ku)
        f[:np.size(loads[0][1])] = np.ravel(loads[0][1])
        taken.append((len(held), np.abs((ku - f)[fixed]).sum() / np.abs(f).sum()))
        return us
    monkeypatch.setattr(cc, "_solve", listen)
    free, disc = (cc.crosscheck(plate(h), MESH, size=1.5)["cases"][0] for h in (None, DISC))
    assert taken[0][0] == 3 and taken[0][1] < 1e-4                        # three nodes, and nothing goes through them
    assert taken[1][1] > 0.5                                              # the disc took half the load again
    assert free["peakStress"] == pytest.approx(BOOK, rel=0.12)
    assert disc["peakStress"] > 1.25 * free["peakStress"]


def test_a_case_that_lost_a_load_is_refused():
    """A hand, a floor or a part's weight left out: on a patch the patch took it and nobody was told."""
    from loadpath.crosscheck import crosscheck
    from loadpath.skinribs import structure
    from loadpath.verify import verify_part
    three = plate(loads=((1, 10), (16, -10), (44, -10)))
    for read in (lambda: crosscheck(three, MESH, size=2.0), lambda: verify_part(three, MESH, max_cells=20_000),
                 lambda: structure(three, "baseline")):
        with pytest.raises(ValueError, match="does not balance"):
            read()
    turned = plate(loads=((1, 10), (59, -10)))                            # the forces add up, the moments do not
    with pytest.raises(ValueError, match="does not balance"):
        crosscheck(turned, MESH, size=2.0)


def test_an_enclosure_s_own_support_goes_and_what_really_holds_it_stays():
    """The spot on the rest face was only there to keep the solve still. A rim the half sits on, or a spot the sizing of ribs does
    not read past (a feel target), stays; a case that leaves something over gets it on the whole skin."""
    from loadpath.enclosure import _held_by_hand
    spot = [{"shape": {"type": "sphere", "center": [30, 12, 0], "r": 3}}]
    rim = [{"region": "skin", "shape": {"type": "box", "min": [-1, -1, -1], "max": [61, 1, 3]}}]

    def held(supports, loads=((1, 10), (16, -10), (44, -10), (59, 10)), **more):
        raw = {"name": "p", "material": "pa12", "process": "mjf", "minMember": 2.0, "designSpace": BOX, "supports": supports,
               "skin": {"thickness": 0.9, "of": BOX}, "goal": {"safetyFactor": 1.5},
               "loadCases": [{"name": "bent", "loads": [line(x, f) for x, f in loads]}], **more}
        return _held_by_hand(raw, None), raw
    over, raw = held(spot)
    assert not over and "supports" not in raw and raw["inertiaRelief"] == {"balanced": True} and study_from_dict(raw).balanced
    assert held(rim)[1]["supports"] == rim and held(spot, structure="search")[1]["supports"] == spot
    over, raw = held(spot, loads=((1, 10), (16, -10), (44, -10)))
    last = raw["loadCases"][0]["loads"][-1]
    assert over == {"bent": (10.0, pytest.approx(290.0, rel=0.05))} and last["region"] == "skin" and last["force"][2] == pytest.approx(10.0)
    assert "supports" not in raw


WARM = {"ambient": 25.0, "skin": {"maxTemp": 48.0, "contact": "hand"}}
AMP = [{"id": "amp", "shape": {"type": "box", "min": [24, 8, 2], "max": [36, 16, 4]}, "body": True, "watts": 0.5, "maxTemp": 85.0}]


def test_a_warm_part_nothing_holds_is_held_to_its_stress_all_the_same():
    """A carried speaker: its heat and its drops. The cases balance, so the stress limit beside the heat reads the same bent
    plate whichever points stop the drift, and nothing goes through them."""
    from loadpath.domain import build_domain
    from loadpath.enclosure import _held_by_hand
    from loadpath.stresslimit import StressLimit
    raw = {**plate().raw, "keepOut": AMP, "cooling": WARM}
    st = study_from_dict(raw)
    assert st.balanced and not st.supports
    dom = build_domain(st, 1.0)
    x = np.ones(dom.mesh.n_elem)
    limit = StressLimit(st, dom, st.elastic(design=True), float(st.material.E))
    u = limit.solves
    u.factor(x)
    us = u.solve([dom.loads[0]], "t")[0]
    f = np.asarray(dom.loads[0], float)
    held = np.flatnonzero(dom.fixed)
    assert len(held) == 6 and np.abs(f[held]).max() < 1e-9                # six ways, and the case asks nothing of them
    free = float(limit.evaluate(x)[0][0])
    disc = {k: v for k, v in raw.items() if k != "inertiaRelief"}
    sd = study_from_dict({**disc, "supports": DISC})
    dd = build_domain(sd, 1.0)
    clamped = float(StressLimit(sd, dd, sd.elastic(design=True), float(sd.material.E)).evaluate(np.ones(dd.mesh.n_elem))[0][0])
    assert np.isfinite(free) and np.isfinite(np.asarray(us)).all() and free <= clamped + 1e-6
    # the enclosure's own spot goes for a warm shell too, and the study it writes is one that can be read
    warm = {**disc, "supports": [{"shape": DISC[0]["shape"]}]}
    _held_by_hand(warm, None)
    assert "supports" not in warm and study_from_dict(warm).balanced
    for more in ({"inertiaRelief": True}, {"feel": {"targets": []}}):
        with pytest.raises(ValueError, match="does not go with a feel block"):
            study_from_dict({**raw, **more})
