"""Tolerance stack-up (loadpath/tolstack.py) against closed forms, and one real chain (docs/TOLERANCES.md)."""
# ci-group: step
import json
import math
import os
import re
import subprocess
import sys
import urllib.error
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath.tolstack import stack_up  # noqa: E402


def _links(*rows, **kw):
    return [{"id": f"d{i}", "nominal": n, "direction": 1 if n_s > 0 else -1, "tol": t, "source": "test", **kw}
            for i, (n, n_s, t) in enumerate(rows)]


def _phi(z):
    return 0.5 * math.erfc(-z / math.sqrt(2))


def _mc_agrees(r):
    m = r["monteCarlo"]
    n = m["samples"]
    assert abs(m["mean"] - r["mean"]) < 4 * r["sd"] / math.sqrt(n) + 1e-6
    # at most a normal's kurtosis here, so the sd's error is at most sd / sqrt(2n)
    assert abs(m["sd"] - r["sd"]) < 4 * r["sd"] / math.sqrt(2 * n) + 1e-6


def test_worst_rss_and_monte_carlo_of_a_normal_chain():
    # 50 - 20 - 29.5 = 0.5; worst 0.1 + 0.2 + 0.2; rss sqrt(0.01 + 0.04 + 0.04) = 0.3
    r = stack_up({"links": _links((50, 1, 0.2), (20, -1, 0.1), (29.5, -1, 0.2)), "gap": {"min": 0.3, "max": 0.8}})
    assert r["nominal"] == pytest.approx(0.5) and r["worst"]["range"] == pytest.approx([0.0, 1.0])
    assert r["rss"]["range"] == pytest.approx([0.2, 0.8]) and r["sd"] == pytest.approx(0.1)
    _mc_agrees(r)
    want = _phi(-2) + _phi(-3)
    assert r["outsideIfNormal"] == pytest.approx(want, rel=1e-4)
    assert abs(r["monteCarlo"]["outside"] - want) < 4 * r["monteCarlo"]["outsideError"]
    assert r["verdict"] == "fails by RSS" and r["passes"] is False
    assert r["moveNominal"] == {"worst": None, "rss": None}      # 0.6 wide band in a 0.5 window


def test_two_uniforms_make_a_triangle():
    # the sum of two uniforms on +-1 is triangular on +-2: P(|x| > 1.5) = (0.5 / 2)^2
    r = stack_up({"links": _links((5, 1, 1), (5, -1, 1), distribution="uniform"), "gap": {"min": -1.5, "max": 1.5}})
    assert r["sd"] == pytest.approx(math.sqrt(2 / 3), rel=1e-5)
    _mc_agrees(r)
    assert abs(r["monteCarlo"]["outside"] - 0.0625) < 4 * r["monteCarlo"]["outsideError"]
    # RSS (1.414) holds, and 6% are outside: said, not hidden
    assert r["passes"] and any("wider than RSS" in w for w in r["warnings"])


def test_bias_sensitivity_and_triangular():
    r = stack_up({"links": [{"id": "a", "nominal": 10, "sensitivity": 0.5, "tol": [-0.3, 0.1], "source": "t",
                             "distribution": "triangular"},
                            {"id": "b", "nominal": 4, "direction": -1, "tol": 0.06, "source": "t", "cp": 2}]})
    assert r["mean"] == pytest.approx(5 - 0.05 - 4) and r["worst"]["tol"] == pytest.approx(0.16)
    assert r["sd"] == pytest.approx(math.hypot(0.1 / math.sqrt(6), 0.01), rel=1e-5)
    assert r["passes"] is None
    _mc_agrees(r)


def test_grouped_links_cancel_or_add():
    same = _links((10, 1, 0.3), (10, 1, 0.4), group="printer")
    assert stack_up({"links": same})["rss"]["tol"] == pytest.approx(0.7)
    r = stack_up({"links": _links((10, 1, 0.3), (10, -1, 0.4), group="printer")})
    assert r["rss"]["tol"] == pytest.approx(0.1) and r["worst"]["tol"] == pytest.approx(0.7)
    _mc_agrees(r)
    by = {c["id"]: c["varianceShare"] for c in r["contributors"]}
    assert by["d1"] == pytest.approx(4) and by["d0"] == pytest.approx(-3)       # the smaller one cancels


def test_contributors_are_ranked_and_the_move_makes_it_hold():
    links = _links((30, 1, 0.1), (10, -1, 0.3), (20, -1, 0.2))
    chain = {"links": links, "gap": {"min": 0}, "goal": "worst"}
    r = stack_up(chain)
    assert [c["id"] for c in r["contributors"]] == ["d1", "d2", "d0"]
    assert [c["varianceShare"] for c in r["contributors"]] == pytest.approx([9 / 14, 4 / 14, 1 / 14], rel=1e-5)
    assert r["moveNominal"]["worst"] == pytest.approx(0.6)
    links[0]["nominal"] += 0.6
    r = stack_up(chain)
    assert r["passes"] and r["verdict"] == "holds at worst case" and r["monteCarlo"]["outside"] == 0


def test_tolerances_come_from_the_named_source():
    from loadpath.fits import HOLES

    def one(**k):
        return stack_up({"links": [{"id": "a", "nominal": 25, **k}]})["contributors"][0]

    assert one(standard="ISO 2768-m")["tol"] == 0.2
    assert one(standard="IT7")["tol"] == pytest.approx(0.0105, abs=2e-4)        # ISO 286-1: IT7 is 21 um at 18-30 mm
    assert one(process="milled")["source"].startswith("ISO 2768-1 class m")
    assert one(process="fdm", material="pla")["tol"] == 0.3
    from loadpath.interiorfits import wall_accuracy
    from loadpath.mechfit import _accuracy
    for by in ("sls", "mjf"):                                                   # a soft part's face is out by one figure wherever it is asked (#285)
        q = one(process=by, material="tpu88a")
        assert q["tol"] == wall_accuracy("tpu88a", by)[0] == _accuracy({"material": "tpu88a", "process": by}) and "Sculpteo" in q["source"]
    h = one(process="fdm", feature="hole", orientation="across")
    assert h["bias"] == HOLES["fdm"]["biasAcross"] and h["tol"] == pytest.approx(0.10 + 0.002 * 25)
    h = one(process={"type": "sls", "holeBias": -0.07, "holeTolerance": 0.04}, feature="hole")
    assert (h["bias"], h["tol"]) == (-0.07, 0.04) and "calibrated" in h["source"]
    with pytest.raises(ValueError, match="no sourced accuracy"):
        one(process="jetting", material="vero")
    assert "no source named" in stack_up({"links": [{"nominal": 1, "tol": 0.1}]})["warnings"][0]


@pytest.mark.parametrize("change, says", [
    ({"links": []}, "at least one"),
    ({"linkz": 1}, "unknown linkz"),
    ({"links": [{"nominal": 1}]}, "one of tol, standard or process"),
    ({"links": [{"nominal": 1, "tol": -0.1}]}, "negative"),
    ({"links": [{"nominal": 1, "tol": float("nan")}]}, "finite"),
    ({"links": [{"nominal": 1, "tol": 0.1, "direction": 2}]}, "direction"),
    ({"links": [{"nominal": 2500, "standard": "ISO 2768-m"}]}, "covers"),
    ({"links": [{"planes": [0, 5], "tol": 0.1}, {"planes": [6, 1], "tol": 0.1}]}, "dimension is missing"),
    ({"gap": {"min": 1, "max": 0}}, "gap.min"),
])
def test_a_bad_chain_says_what_is_wrong(change, says):
    with pytest.raises(ValueError, match=re.escape(says)):
        stack_up({"links": [{"nominal": 1, "tol": 0.1}], **change})


def test_a_links_own_tolerance_replaces_the_default():
    r = stack_up({"defaults": {"process": "fdm", "material": "pla"},
                  "links": [{"id": "print", "nominal": 9}, {"id": "bought", "nominal": 8, "direction": -1,
                                                            "tol": 0.05, "source": "datasheet"},
                            {"id": "nylon", "nominal": 1, "process": "sls", "material": "pa12"}]})
    assert {c["id"]: c["tol"] for c in r["contributors"]} == {"print": 0.3, "bought": 0.05, "nylon": 0.3}


def _doc_chain():
    return json.loads(re.search(r"```json\n(.*?)```", (ROOT / "docs" / "TOLERANCES.md").read_text(), re.S).group(1))


def test_the_documented_chain_by_hand(tmp_path):
    chain = _doc_chain()
    chain.pop("assembly")
    f = tmp_path / "chain.json"
    f.write_text(json.dumps(chain))
    p = subprocess.run([sys.executable, "-m", "loadpath", "tolstack", str(f)], capture_output=True, text=True, cwd=ROOT)
    assert p.returncode == 1, p.stderr
    r = json.loads(p.stdout)
    # 3.5 + 7 + 20 + 3 - 5 - 28, six dimensions at +-0.3
    assert r["nominal"] == pytest.approx(0.5) and r["worst"]["tol"] == pytest.approx(1.8)
    assert r["rss"]["tol"] == pytest.approx(0.3 * math.sqrt(6), rel=1e-5)
    assert abs(r["monteCarlo"]["outside"] - _phi(-0.5 / (0.1 * math.sqrt(6)))) < 4 * r["monteCarlo"]["outsideError"]
    assert r["moveNominal"]["rss"] == pytest.approx(0.3 * math.sqrt(6) - 0.5, rel=1e-4)


def test_faces_are_read_off_every_placement_of_a_step_part(tmp_path):
    pytest.importorskip("OCP")
    from loadpath.tolstack import read_faces
    trimesh_box = pytest.importorskip("OCP.BRepPrimAPI").BRepPrimAPI_MakeBox
    from OCP.STEPControl import STEPControl_StepModelType, STEPControl_Writer

    w = STEPControl_Writer()
    w.Transfer(trimesh_box(4.0, 5.0, 6.0).Shape(), STEPControl_StepModelType.STEPControl_AsIs)
    path = str(tmp_path / "box.step")
    w.Write(path)
    from loadpath.stepparts import parts_in
    name = parts_in(path)[0].name
    assert read_faces(path, np.array([0, 0, 1.0]), [name])[name] == [[0.0, 6.0]]
    chain = {"assembly": "box.step", "axis": "z", "links": [{"id": "a", "part": name, "planes": [0, 6], "tol": 0.1}]}
    assert stack_up(chain, base_dir=str(tmp_path))["assembly"]["facesChecked"] == 2
    chain["links"][0]["planes"] = [0, 5.9]
    with pytest.raises(ValueError, match="no placement"):
        stack_up(chain, base_dir=str(tmp_path))


def test_the_documented_chain_is_the_assemblys():
    pytest.importorskip("OCP")
    from loadpath.evals.truth import fetch

    src = next(s for s in fetch.load_manifest()["sources"] if s["id"] == "openbvm-planetary-gear")
    if not os.path.exists(fetch.path_of(src)):
        try:
            fetch.fetch(src)
        except (urllib.error.URLError, TimeoutError) as exc:
            pytest.skip(f"no network for the assembly: {exc}")
    r = stack_up(_doc_chain(), base_dir=fetch.cache_dir())
    assert r["assembly"]["facesChecked"] == 12 and r["nominal"] == pytest.approx(0.5)
