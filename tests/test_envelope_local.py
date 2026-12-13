"""The envelope's probe search on a coarser grid, and the patchwise side changes."""
import numpy as np
import trimesh

from loadpath import envelope
from loadpath.envelope import _topology, _unsafe, outer_envelope


def test_coarse_search_finds_the_same_probe_as_the_whole_ladder_on_the_fine_grid():
    s = trimesh.creation.icosphere(subdivisions=4, radius=30.0)
    c = s.triangles_center
    f = s.faces[~((c[:, 2] > 0) & (np.hypot(c[:, 0], c[:, 1]) < 6.0))]
    probes = []
    for above in (np.inf, 0.0):
        envelope.COARSE_ABOVE = above
        try:
            rep = outer_envelope(s.vertices, f, pitch=1.0)[3]
        finally:
            envelope.COARSE_ABOVE = 2e6
        probes.append(rep["probe"])
    assert probes[0] == probes[1] and rep["closed"]


def test_a_patch_of_side_changes_that_makes_a_handle_is_flagged_and_a_harmless_one_is_not():
    F0 = np.full((20, 20, 20), 1.0)
    F0[3:7, 3:8, 3:8] = -1.0                      # one block
    F0[13:17, 3:8, 3:8] = -1.0                    # another, four nodes away
    F1 = F0.copy()
    F1[7:13, 4:7, 4:7] = -1.0                     # a bridge between them: the two shells become one
    near = np.argwhere(F1 != F0)
    flip = np.ones(len(near), bool)
    bad = _unsafe(F0, F1, near, flip)
    assert _topology(F1 < 0) != _topology(F0 < 0)
    assert bad.all()
    G = F0.copy()
    G[7, 4:7, 4:7] = -1.0                         # a bump on the first block's face: nothing changes
    nr = np.argwhere(G != F0)
    assert not _unsafe(F0, G, nr, np.ones(len(nr), bool)).any()


def test_the_cli_passes_seal_as_auto_true_or_false(monkeypatch=None):
    import json
    from loadpath import __main__ as cli, resurface as rs

    seen = []
    keep = rs.resurface_file
    rs.resurface_file = lambda *a, **k: seen.append(k["seal"]) or dict(valid=True, freeEdges=0)
    try:
        for flag in ([], ["--seal"], ["--no-seal"]):
            import contextlib
            import io
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["resurface", "x.stl", *flag])
    finally:
        rs.resurface_file = keep
    assert seen == ["auto", True, False]


def test_the_cli_exit_says_when_the_shape_was_lost():
    from loadpath.__main__ import _resurface_exit

    good = dict(valid=True, freeEdges=0, shapeGate={"pass": True, "lostP99": 0.2, "ratio": 1.1, "limit": 4.0})
    assert _resurface_exit(good) == (0, None)
    assert _resurface_exit(dict(good, shapeGate=None))[0] == 0              # no gate run: nothing known lost
    code, why = _resurface_exit(dict(good, shapeGate={"pass": False, "lostP99": 5.1, "ratio": 30.0, "limit": 4.0}))
    assert code == 3 and "shape" in why and "5.1" in why
    assert _resurface_exit(dict(good, freeEdges=2))[0] == 1
    assert _resurface_exit(dict(good, valid=False))[0] == 1


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
