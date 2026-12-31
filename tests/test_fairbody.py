"""Exteriors that are smooth bodies (fairbody.py, shroud.form "fair"): what
they must hold, that they stay Class A, the exact STEP, and the refusal."""
import copy
import json

import numpy as np
import pytest
from test_shroud import LINK, ROOT

from loadpath.fairbody import Body, Holder, Mover, harmonics
from loadpath.shroud import _options, expand_shroud, write_shroud
from loadpath.spec import study_from_dict


def _link(**shroud):
    d = copy.deepcopy(LINK)
    d["shroud"].update(form="fair", rounds=1, **shroud)
    return d


def test_harmonics_are_orthonormal():
    x, w = np.polynomial.legendre.leggauss(12)
    t = np.arange(24) * 2 * np.pi / 24
    T, P = np.meshgrid(t, np.arccos(x), indexing="ij")
    B = harmonics(T.ravel(), P.ravel(), 9)
    W = np.tile(w * 2 * np.pi / 24, 24)
    assert np.abs(B.T @ (W[:, None] * B) - np.eye(B.shape[1])).max() < 1e-12


def test_distance_to_a_ball():
    b = Body.ellipsoid([1, 2, 3], [5, 5, 5], 0)
    p = np.array([[1, 2, 3], [9, 2, 3], [1, 2, 7.]])
    assert np.allclose(b.sdf(p), [-5, 3, -1], atol=0.01)


def test_fair_link_holds_everything_and_writes_an_exact_class_a_step(tmp_path):
    (tmp_path / "link.json").write_text(json.dumps(_link()))
    r = write_shroud(str(tmp_path / "link.json"), str(tmp_path / "out"), base_dir=str(ROOT))
    rep = r["shroud"]["envelope"]["fair"]
    # the holds are met to well inside the half cell they are given over the skin and its gap
    assert min(rep["slack"].values()) > -0.5 * r["shroud"]["envelope"]["pitch"]
    J = [h["J"] for h in rep["history"]]
    assert J == sorted(J, reverse=True)
    ext = r["exterior"]
    assert ext["class"] in ("A", "A+") and ext["counts"]["openEdges"] == 0 and ext["counts"]["faces"] < 30

    from loadpath.booleans import volume
    from loadpath.step import read_step
    z = np.load(r["envelope"])
    grid = (z["distance"] <= 0).sum() * float(z["pitch"]) ** 3
    bores = 2 * np.pi * 25 * 14                       # the bosses' two, which the envelope does not cut
    assert volume(read_step(ext["step"])) + bores == pytest.approx(grid, rel=0.1)


def test_a_mounting_face_is_cut_not_avoided():
    d = _link()
    d["designSpace"]["min"][2] = -7                   # both bosses stand on the floor now
    d.pop("shroud")
    study = study_from_dict(d, str(ROOT))
    h = Holder(study, ["board"], 3.0)
    assert h.walls == [(2, -1, -7.0)]
    b = Mover(h).first()
    assert b.mesh()[0][:, 2].min() < -7


def test_what_cannot_be_held_is_refused():
    d = _link()
    d["designSpace"]["max"][0] = 69                   # flush with the far boss: no room for a smooth end
    d["designSpace"]["min"][2], d["designSpace"]["max"][2] = -7.5, 7.5
    d["shroud"]["conceal"] = ["neighbour"]            # against a wall, no room for its skin
    with pytest.raises(ValueError, match="no smooth closed body"):
        expand_shroud(d, str(ROOT))
    with pytest.raises(ValueError, match="form"):
        _options({"form": "round"})
