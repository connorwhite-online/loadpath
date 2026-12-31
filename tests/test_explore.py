"""
explore.py and costing.py: the routes a study fans out to, the cost model's
shape, and one tiny end-to-end explore (two methods, quick mode).

Run: `python -m pytest tests/test_explore.py`.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath import costing  # noqa: E402
from loadpath.explore import DEFAULT_METHODS, plan  # noqa: E402
from loadpath.schema import lint  # noqa: E402

ARM = json.loads((ROOT / "loadpath/evals/cases/arm-link.json").read_text())
TINY = {
    "name": "tiny",
    "designSpace": {"type": "box", "min": [0, -15, -4], "max": [60, 15, 4]},
    "preserve": [{"id": "eye", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z", "length": 8, "r": 9}}],
    "keepOut": [{"id": "pin", "shape": {"type": "cylinder", "center": [48, 0, 0], "axis": "z", "length": 12, "r": 4}}],
    "supports": [{"shape": {"type": "box", "min": [-1, -16, -5], "max": [0.01, 16, 5]}}],
    "loadCases": [{"name": "pull", "loads": [{"region": "pin", "force": [0, -80, 0]}]}],
    "material": "pa12",
    "goal": {"volumeFraction": 0.4},
    "minMember": 3.0,
    "maxIterations": 25,
    "resolution": {"pitch": 2.0},
}


def test_default_plan_one_route_per_method():
    p = plan(ARM, base_dir=str(ROOT))
    assert [r["method"] for r in p["routes"]] == list(DEFAULT_METHODS)
    by = {r["method"]: r["study"] for r in p["routes"]}
    assert by["fdm"]["process"] == {"type": "fdm"} and by["fdm"]["material"] == "petg"
    # cast and milled: no layered process, the access constraint along the thin axis (z here)
    assert p["thinAxis"] == "z"
    assert "process" not in by["cast"] and by["cast"]["casting"] == {"draw": "+z", "sides": 2}
    assert by["milled-3axis"]["milling"]["directions"] == ["+z", "-z"]
    for r in p["routes"]:
        assert not [x for x in lint(r["study"], "study") if x["level"] == "error"], r["id"]
        assert "explore" not in r["study"] and r["study"]["name"].endswith(r["id"])


def test_materials_go_to_the_methods_that_make_them():
    p = plan(ARM, {"methods": ["fdm", "mjf", "lpbf", "milled-5axis"],
                   "materials": ["petg", "pa12", "ti64", "7075-t6"]}, str(ROOT))
    ids = [r["id"] for r in p["routes"]]
    assert ids == ["fdm-petg", "fdm-pa12", "mjf-pa12", "lpbf-ti64", "milled-5axis-7075-t6"], ids
    # 5-axis cuts from all six sides: no directions given
    assert "directions" not in p["routes"][-1]["study"]["milling"]
    p = plan(ARM, {"routes": [{"method": "cast", "material": "pla"}, {"method": "cnc", "material": "6061"}]},
             str(ROOT))
    assert [r["id"] for r in p["routes"]] == ["milled-3axis-6061-t6"]
    assert p["skipped"] and "pla" in p["skipped"][0]["why"]


def test_route_keeps_the_studys_own_process_settings():
    st = {**ARM, "process": {"type": "fdm", "buildDirection": "+y", "interlayer": 0.5}, "material": "petg"}
    by = {r["method"]: r["study"] for r in plan(st, {"methods": ["fdm", "lpbf"]}, str(ROOT))["routes"]}
    assert by["fdm"]["process"] == {"type": "fdm", "buildDirection": "+y", "interlayer": 0.5}
    assert by["lpbf"]["process"] == {"type": "lpbf", "buildDirection": "+y"}


def test_cost_model_shape():
    box = trimesh.creation.box((100, 30, 20))      # 60 cm^3
    rows = {m: costing.estimate(m, mat, box, mass=60 * d)
            for m, mat, d in (("fdm", "petg", 1.27), ("mjf", "pa12", 1.01), ("sla", "resin-tough", 1.1),
                              ("lpbf", "alsi10mg", 2.67), ("lpbf", "ti64", 4.41), ("cast", "a356-t6", 2.685),
                              ("milled-3axis", "6061-t6", 2.7), ("milled-5axis", "6061-t6", 2.7))}
    for m, r in rows.items():
        assert r["unitCost"] > 0 and r["leadDays"] > 0, m
    # titanium costs more than aluminium on the same machine; 5 axes more than 3
    assert rows["lpbf"]["material"] == "ti64" and rows["lpbf"]["unitCost"] > \
        costing.estimate("lpbf", "alsi10mg", box, mass=160)["unitCost"]
    assert rows["milled-5axis"]["unitCost"] > rows["milled-3axis"]["unitCost"]
    # tooling spreads over the order: a cast part gets much cheaper per piece
    one = costing.estimate("cast", "a356-t6", box, mass=161)
    many = costing.estimate("cast", "a356-t6", box, mass=161, quantity=500)
    assert many["unitCost"] < 0.2 * one["unitCost"] and many["leadDays"] > one["leadDays"]
    # a slicer's print time replaces the estimate
    sliced = costing.estimate("fdm", "petg", box, mass=76, print_seconds=3600)
    assert sliced["machineHours"] == 1.0 and "slicer" in sliced["note"]
    # overrides: a cheaper machine rate, a material price
    cheap = costing.estimate("fdm", "petg", box, mass=76, rates={"fdm": {"machinePerHour": 1.0},
                                                                 "materialPrice": {"petg": 10}})
    assert cheap["unitCost"] < rows["fdm"]["unitCost"] and cheap["materialPricePerKg"] == 10
    lp = costing.estimate("lpbf", "alsi10mg", box, mass=160)
    xo = costing.crossover([{**lp, "route": "lpbf"}, {**one, "route": "cast"}], (1, 1000))
    assert xo[0]["route"] == "lpbf" and xo[1]["route"] == "cast"


# published prices the cost model is held to, and how far off it is allowed to be (costing.py's docstring says which of
# them it was fitted to)
def _moulded(resin, grams, quantity=10000, rates=None, envelope=453.6, slides=0):
    # SSG's housing: 140 x 90 x 36 mm, 2.2 mm wall
    return costing.estimate("moulded", resin, geometry=FLAT, mass=grams, quantity=quantity, rates=rates,
                            moulding={"wall": 2.2, "projectedCm2": 126.0, "envelopeCm3": envelope, "slides": slides})


FLAT = {"volume": 1.0, "extent": [1, 1, 1], "surface": 1.0, "box": 1.0, "height": 1.0}


def test_moulded_cost_against_published_prices():
    quoted = {"pp": (66, 0.50), "abs": (76, 0.62), "pc": (87, 0.76), "pom": (102, 0.77), "pa66": (83, 0.78),
              "pa66-gf30": (99, 0.89)}
    for resin, (grams, price) in quoted.items():
        e = _moulded(resin, grams)
        assert 0.68 < sum(e["breakdown"].values()) / price < 1.05, (resin, e["breakdown"])
    # its mould, and a UK broker's two (18.9 and 1610 cm^3, GBP at 1.35)
    assert abs(_moulded("abs", 76)["fixedCost"] / 17029 - 1) < 0.25
    for envelope, pounds in ((18.9, 3816), (1610, 11232)):
        e = _moulded("abs", 10, 1, costing.OVERSEAS, envelope)
        assert abs((e["fixedCost"] - 285) / (1.35 * pounds) - 1) < 0.1, e["fixedCost"]
    # conduction: twice the wall, four times the wait; ABS near the 1.7 s/mm^2 DFMA gives
    assert abs(costing.cooling("abs", 4.0) / costing.cooling("abs", 2.0) - 4) < 1e-9
    assert 1.5 < costing.cooling("abs", 1.0) < 2.1


def test_sheet_cost_against_published_prices():
    def unit(material, grams, q, area, cut, holes, bends, rates=None):
        return costing.estimate("sheet", material, geometry=FLAT, mass=grams, quantity=q, rates=rates,
                                blank={"areaCm2": area, "cutMm": cut, "insideCuts": holes, "bends": bends})["unitCost"]
    # SendCutSend's galvanised bracket, not among the parts the rates were fitted to (its inserts are in the price)
    for q, price in ((1, 38.04), (100, 9.80)):
        assert abs(unit("crs", 246, q, 209, 720, 10, 1) / price - 1) < 0.15
    # Komacut's 200 x 120 x 2 mm blank with 0, 1, 2 and 4 bends
    komacut = {0: (22.71, 1.71, 0.79, 0.74), 1: (30.00, 2.86, 1.60, 1.50), 2: (30.82, 3.50, 2.14, 2.03),
               4: (32.23, 4.30, 2.80, 2.67)}
    for bends, prices in komacut.items():
        for q, price in zip((1, 25, 500, 2500), prices):
            assert abs(unit("crs", 377, q, 240, 722, 4, bends, costing.OVERSEAS) / price - 1) < 0.10, (bends, q)


def test_cheapest_route_changes_at_the_right_quantity():
    rows = [{"route": "a", "fixedCost": 0, "orderCost": 10}, {"route": "b", "fixedCost": 100, "orderCost": 105},
            {"route": "never", "fixedCost": 90000, "orderCost": 90004}, {"route": "c", "fixedCost": 10000, "orderCost": 10001}]
    got = costing.switches(rows)
    assert [(r["from"], r["route"]) for r in got] == [(1, "a"), (21, "b"), (2476, "c")]
    cheapest = lambda q: min(rows, key=lambda r: r["fixedCost"] + q * (r["orderCost"] - r["fixedCost"]))["route"]
    for r, before in zip(got[1:], got):
        assert cheapest(r["from"]) == r["route"] and cheapest(r["from"] - 1) == before["route"]


def test_moulded_and_sheet_routes_say_what_they_cannot_make():
    motor = json.loads((ROOT / "examples/explore/motor-bracket.json").read_text())
    assert not [x for x in lint(motor, "study") if x["level"] == "error"]
    p = plan(motor, {"methods": ["moulded", "sheet"]}, str(ROOT))
    assert [r["id"] for r in p["routes"]] == ["sheet-5052-h32", "sheet-crs"]
    assert [s["method"] for s in p["skipped"]] == ["moulded"] and "pilot" in p["skipped"][0]["why"]
    crank = json.loads((ROOT / "loadpath/evals/cases/bell-crank.json").read_text())
    p = plan(crank, {"methods": ["moulded", "sheet"]}, str(ROOT))
    assert [r["id"] for r in p["routes"]] == ["moulded-pa66-gf30"]
    assert "one thickness" in p["skipped"][0]["why"]
    shelf = json.loads((ROOT / "loadpath/evals/cases/wall-bracket.json").read_text())
    p = plan(shelf, {"methods": ["mjf", "sheet"]}, str(ROOT))
    assert "acts on a face" in p["skipped"][0]["why"]


def test_study_reads_as_a_sheet_spec():
    from loadpath.routes import sheet

    motor = json.loads((ROOT / "examples/explore/motor-bracket.json").read_text())
    s = sheet(motor, "crs")
    at = {m["id"]: m for m in s["mounts"]}
    # the motor's screws are bolted to the motor (y = 5), the base's to what the part stands on (z = 0)
    assert at["m3-a"]["at"] == [15.5, 5.0, 50.5] and at["m3-a"]["normal"] == [0, 1, 0]
    assert at["m4-b"]["at"] == [-15.0, 35.0, 0.0] and at["m4-b"]["normal"] == [0, 0, -1]
    assert s["supports"] == ["m4-a", "m4-b"] and s["bodies"][0]["mounts"] == ["m3-a", "m3-b", "m3-c", "m3-d"]
    assert s["cutouts"] == [{"at": [0.0, 5.0, 35.0], "diameter": 23.0}]
    # both ways the study can be stood on its head give the same reading
    flip = json.loads(json.dumps(motor))
    for k in flip["keepOut"] + flip["preserve"]:
        if "p0" in k["shape"]:
            k["shape"]["p0"], k["shape"]["p1"] = k["shape"]["p1"], k["shape"]["p0"]
    assert sheet(flip, "crs") == s
    got = sheet(motor, "crs", {"backed": True, "safetyFactor": 2.0})
    assert got["backed"] and got["safetyFactor"] == 2.0


def test_explore_end_to_end_tiny():
    with tempfile.TemporaryDirectory() as tmp:
        sp = os.path.join(tmp, "tiny.json")
        Path(sp).write_text(json.dumps(TINY))
        out = os.path.join(tmp, "out")
        env = dict(os.environ, PYTHONPATH=str(ROOT), LOADPATH_NO_RENDER="1")
        p = subprocess.run([sys.executable, "-m", "loadpath", "explore", sp, "--out", out, "--quick",
                            "--methods", "mjf,milled-3axis", "--quantity", "5", "--rank", "cost"],
                           capture_output=True, text=True, env=env, timeout=900)
        assert p.returncode in (0, 1), p.stderr[-2000:]
        rep = json.loads(Path(out, "report.json").read_text())
        assert [r["method"] for r in rep["routes"]].count("mjf") == 1 and len(rep["routes"]) == 2
        for r in rep["routes"]:
            assert r["mass"] > 0 and r["unitCost"] > 0 and os.path.exists(r["stl"]), r
        # the milled part is aluminium: heavier than the nylon one at the same volume fraction
        by = {r["method"]: r for r in rep["routes"]}
        assert by["milled-3axis"]["mass"] > by["mjf"]["mass"]
        assert rep["rank"] == "cost" and rep["quantity"] == 5
        assert Path(out, "explore.md").exists()
        # a second explore in the same folder reads the routes back
        p2 = subprocess.run([sys.executable, "-m", "loadpath", "explore", sp, "--out", out, "--quick",
                             "--methods", "mjf,milled-3axis", "--quantity", "5", "--rank", "cost"],
                            capture_output=True, text=True, env=env, timeout=300)
        rep2 = json.loads(Path(out, "report.json").read_text())
        assert all(r.get("reused") for r in rep2["routes"]), p2.stderr[-2000:]
