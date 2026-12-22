"""
A part is one piece (onepiece.py, 2026-11-24): two halves that each stand on
their own supports and carry their own load to them come out as two parts
under the load cases alone, because every case holds every support at once
and nothing asks one half to hold the other. The handled state (held at one
support group, the part locating the others) is what makes it one part, and
the optimizer holds it when asked (SimpOptions.one_piece).

The part here is a ceiling plate for two lamps, each hook nearer its own
screw: a development part, not one of the held-out set.

Run: `python3 tests/test_one_piece.py` (about a minute).
"""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath.domain import build_domain  # noqa: E402
from loadpath.onepiece import handled, interface_groups, split_supports, support_groups  # noqa: E402
from loadpath.simp import SimpOptions, filter_radius, optimize  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402


def _cyl(c, r, length):
    return {"type": "cylinder", "center": c, "axis": "z", "length": length, "r": r}


TWIN = {
    "name": "twin-lamp-plate",
    "designSpace": [{"type": "box", "min": [-50, -15, 0], "max": [50, 15, 8]}],
    "preserve": [{"id": "sL", "shape": _cyl([-42, 0, 4], 5, 8)}, {"id": "sR", "shape": _cyl([42, 0, 4], 5, 8)},
                 {"id": "hL", "shape": _cyl([-30, 0, 4], 4, 8)}, {"id": "hR", "shape": _cyl([30, 0, 4], 4, 8)}],
    "supports": [{"shape": _cyl([-42, 0, 0.5], 5, 1.0), "fix": "xyz"},
                 {"shape": _cyl([42, 0, 0.5], 5, 1.0), "fix": "xyz"}],
    "loadCases": [{"name": "hang", "loads": [{"region": "hL", "force": [0, 0, 40]},
                                             {"region": "hR", "force": [0, 0, 40]}]},
                  {"name": "swing", "loads": [{"region": "hL", "force": [0, 8, 20]},
                                              {"region": "hR", "force": [0, 8, 20]}]}],
    "material": "petg", "goal": {"volumeFraction": 0.12}, "minMember": 3.0,
}


def _domain(raw=TWIN):
    return build_domain(study_from_dict(copy.deepcopy(raw), base_dir="."), pitch=2.0)


def _run(d, one_piece):
    return optimize(d, 0.36, SimpOptions(volume_fraction=0.12, filter_radius=filter_radius(d, 3.0),
                                         max_iterations=120, one_piece=one_piece))


def test_the_supports_are_two_groups_and_the_handled_state_holds_one():
    d = _domain()
    groups = support_groups(d)
    assert len(groups) == 2
    hp = handled(d, 3.0)
    held = hp.domain.fixed.reshape(-1, 3)
    assert held[groups[0]].all() and not held[groups[1]].any(), "held at one group, free at the other"
    # the other screw and each hook's ring (interfaces that hold nothing) are
    # located: three groups, each pushed by a unit force along each axis
    assert len(interface_groups(d)) == 2
    # one case per other group and axis: its own unit push
    assert len(hp.domain.loads) == 3 * len(hp.bounds) == 9
    for i, f in enumerate(hp.domain.loads):
        net = f.reshape(-1, 3).sum(axis=0)
        assert abs(net[i % 3] - 1.0) < 1e-9 and abs(net).sum() - 1.0 < 1e-9, "a unit push per group along each axis"
    # 3 mm bars from the held group to each: L / EA + 2 L^3 / 3EI at unit modulus
    bar = lambda L: L / (np.pi * 9 / 4) + 2 * L ** 3 / (3 * np.pi * 81 / 64)
    want = bar(84.0) + bar(12.0) + bar(72.0)
    assert abs(hp.bound / want - 1.0) < 0.1, (hp.bound, want)


def test_an_unsolvable_handled_state_is_a_part_in_pieces_not_a_crash():
    """The handled solve of a design with a piece joined by almost nothing may
    not converge (112 wrist holder, 2026-11-30): the step reports it and goes
    on, the weight rising, instead of raising out of the run."""
    from types import SimpleNamespace

    from loadpath.simp import _one_piece_step

    class Fe:
        def solve(self, *a, **k):
            raise RuntimeError("linear solve did not converge (1200 iterations); the structure may be a mechanism")

    piece = {"case": SimpleNamespace(bound=1.0, domain=SimpleNamespace(loads=[])), "fe": Fe(), "us": [None] * 3, "w": 0.0}
    rec, g = _one_piece_step(piece, None, None, 1e-6, 1.0)
    assert g is None and rec["onePieceUnsolved"] and piece["w"] > 0 and piece["r"] == float("inf")
    rec2, _ = _one_piece_step(piece, None, None, 1e-6, 1.0)
    assert rec2["onePieceWeight"] > rec["onePieceWeight"], "the weight keeps rising while it cannot be solved"


def test_a_part_held_by_one_node_is_held_against_rotation_too():
    from loadpath.onepiece import _rigid

    line = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]])
    assert not _rigid(line[:1]) and not _rigid(line), "one node or a line is a hinge"
    assert _rigid(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]))


def test_a_seat_the_part_presses_on_is_not_an_interface_it_locates():
    # the plate pressed up against the ceiling over its whole back as well:
    # in the handled state the ceiling is not there, so the screws are
    # still two groups to join
    raw = copy.deepcopy(TWIN)
    raw["supports"] = raw["supports"] + [
        {"shape": {"type": "box", "min": [-51, -16, -0.5], "max": [51, 16, 0.3]}, "push": "+z"}]
    d = _domain(raw)
    assert d.seats and len(support_groups(d)) == 2


def test_one_support_group_has_nothing_to_locate():
    raw = copy.deepcopy(TWIN)
    raw["supports"] = [{"shape": {"type": "box", "min": [-51, -16, -1], "max": [51, 16, 0.5]}, "fix": "xyz"}]
    assert handled(_domain(raw), 3.0) is None


def test_halves_on_their_own_screws_come_out_as_one_part_when_held():
    d = _domain()
    loose = _run(d, None)
    assert split_supports(d, loose.xphys) == 2, "the gap this closes: two halves, each on its own screw"
    held = _run(d, 3.0)
    assert split_supports(d, held.xphys) == 1, "held in one piece"
    rec = held.history[-1]
    assert rec["onePiece"] <= 1.0, rec
    assert abs(rec["volume"] - 0.12) < 0.005
    # the tie costs the cases next to nothing (here the joined part is the stiffer)
    assert held.compliance <= 1.05 * loose.compliance, (held.compliance, loose.compliance)


TESTS = [test_the_supports_are_two_groups_and_the_handled_state_holds_one,
         test_a_seat_the_part_presses_on_is_not_an_interface_it_locates, test_one_support_group_has_nothing_to_locate,
         test_halves_on_their_own_screws_come_out_as_one_part_when_held]

if __name__ == "__main__":
    for t in TESTS:
        t()
        print("ok", t.__name__)


def test_a_block_joined_by_an_edge_only_is_dropped_from_the_handled_state():
    from types import SimpleNamespace
    from loadpath.onepiece import edge_only_nodes
    cells = np.array([(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 1, 0)])
    nid = {}
    enode = []
    for c in cells:
        row = []
        for d in np.ndindex(2, 2, 2):
            key = tuple(c + np.array(d))
            row.append(nid.setdefault(key, len(nid)))
        enode.append(row)
    mesh = SimpleNamespace(elem_ijk=cells, enode=np.array(enode), n_nodes=len(nid))
    dom = SimpleNamespace(mesh=mesh, dims=(5, 3, 2))
    out = edge_only_nodes(dom)
    # the corner block's own nodes are held; the nodes on the shared edge are the main block's
    own = {nid[(3 + a, 1 + b, c)] for a, b, c in np.ndindex(2, 2, 2)}
    shared = {nid[(3, 1, 0)], nid[(3, 1, 1)]}
    assert set(np.flatnonzero(out)) == own - shared


def test_a_coarse_start_that_stands_in_pieces_is_dropped():
    """The coarse grid can lose a ring (SO-ARM102 base, 2026-11-30): the fine
    run started from a design with its screws cut loose never recovered."""
    from types import SimpleNamespace
    from unittest import mock

    from loadpath import study as st

    raw = copy.deepcopy(TWIN)
    raw["onePiece"] = True
    stu = study_from_dict(raw, base_dir=".")
    d = build_domain(stu, pitch=2.0)
    fake = SimpleNamespace(pitch=4.0, origin=d.origin, full_grid=lambda x: np.zeros((50, 50, 50)))
    with mock.patch.object(st, "build_domain", return_value=fake), \
            mock.patch.object(st, "optimize", return_value=SimpleNamespace(x=None)):
        assert st._coarse_start(stu, d, 0.12, 3.0, lambda: False) is None
        stu.raw["onePiece"] = False
        assert st._coarse_start(stu, d, 0.12, 3.0, lambda: False) is not None
