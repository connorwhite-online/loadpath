# ci-group: study
"""The one run from a parts list to a scored product (evals/flow.py): it types the commands a person types, answers what they stop at, and names
each thing a step did not hand on. `loadpath product` is the real one here; the plan and the finished body, hours of work, are stood in for."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from loadpath.evals import flow  # noqa: E402
from loadpath.product import describe  # noqa: E402

LIST = """| Part | Qty | Note |
|---|---|---|
| Sensor board 30 x 20 x 4 mm, 5 g | 1 | |
| LiPo battery 502530, 400mAh | 1 | |
| Vibration motor | 1 | glued in |
| M2 screw | 4 | |
| Ribbon cable 60 mm | 1 | |
| Case front | 1 | 3D printed |
| Case button | 2 | 3D printed |
"""


@pytest.fixture
def small(tmp_path, monkeypatch):
    """A 50 x 40 x 20 mm closed box and a list with one of each kind of line, and an enclosure that writes what it is told to."""
    import trimesh

    from loadpath.evals import bom
    form, lst = tmp_path / "box.stl", tmp_path / "list.md"
    trimesh.creation.box([50, 40, 20]).export(form)
    lst.write_text(LIST)
    c = {"name": "small", "form": str(form), "list": str(lst), "truth": str(tmp_path),
         "answer": {"given": {"use": "hand", "material": "pa12", "process": "sls"}, "said": {"board.size": "30x20x4, 5"}}}
    monkeypatch.setattr(bom, "case", lambda name, out, truth=None: (os.makedirs(out, exist_ok=True), c)[1])
    real, seen = flow._call, []

    def call(args, log, minutes):
        seen.append(args)
        if args[1] == "product":
            return real(args, log, minutes)
        os.makedirs(args[args.index("--out") + 1], exist_ok=True)
        with open(os.path.join(args[args.index("--out") + 1], "enclosure.json"), "w") as fh:
            json.dump({"placement": {"components": {"board": {}}, "blocked": {"pouch-cell-2": {"reason": "no room: 0.4 mm short"}},
                                     "tooTight": [{"part": "board", "axis": "x", "room": 0.12, "need": 0.36}]}, "split": {"cut": {"normal": "+z"}},
                       "holds": {"ok": False, "why": ["pouch-cell-2: no room: 0.4 mm short", "the halves come apart in a drop", "board: nothing stops it going +x"]}, "warnings": []}, fh)
        return {"command": " ".join(args), "exit": 0, "seconds": 1.0}
    monkeypatch.setattr(flow, "_call", call)
    return tmp_path, seen


def test_one_run_answers_what_it_is_asked_and_names_each_broken_join(small):
    """What the list says and the brief has no place for (screws, a cable, a button), a part left out, a lead nobody draws and the plan's own faults
    each come out once, under the area that owns them; and the brief that is planned is the one `loadpath product` wrote."""
    tmp, seen = small
    r = flow.flow("small", str(tmp / "out"))
    said = {k: [x["what"] for x in s["lacked"]] for k, s in r["steps"].items()}
    assert len(said["list"]) == 3 and all(any(w in x for x in said["list"]) for w in ("x M2 screw", "Ribbon cable", "x Case button"))
    rep = json.loads((tmp / "out" / "small" / "product" / "product.json").read_text())
    assert [x["name"] for x in rep["lines"] if x.get("notDesigned")] == ["Case button"] and "not designed here: draw them yourself: Case button" in describe(rep)
    assert len(said["parts"]) == 1 and "motor" in said["parts"][0].lower()
    assert any("pouch-cell" in x for x in said["wiring"]), said
    assert said["placement"][0] == "pouch-cell-2 not placed: no room: 0.4 mm short" and said["placement"][1].startswith("board: 0.12 mm of room along x")
    assert said["closing"] == ["the halves come apart in a drop"] and said["holding"] == ["board: nothing stops it going +x"]
    assert r["reached"] is None and r["furthest"] == "closing" and r["handFixes"] == sum(map(len, said.values()))
    assert [a[1] for a in seen].count("enclosure") == 1 and seen[-1][2] == str(tmp / "out" / "small" / "product" / "product.brief.json")
    t = flow.table([r])
    assert "0 of 1 products finished" in t and "boards and wiring: pouch-cell" in t


def test_a_step_counts_only_when_every_step_before_it_is_done():
    ok = {"handedOn": {"x": 1}, "lacked": []}
    bad = {"handedOn": {"x": 1}, "lacked": [flow.lack("placement", "a part")]}
    assert flow.reached({k: ok for k in flow.STEPS}) == "score"
    assert flow.reached({**{k: ok for k in flow.STEPS}, "wiring": bad}) == "boards"
    body = {"gates": {"ragged": {"verdict": "fail", "fails": ["rim of port"], "unmeasured": []}, "surface": {"verdict": "unmeasured", "fails": [], "unmeasured": ["no STEP"]}}, "first": "ragged"}
    from loadpath.evals.bodies import GATES
    every = {"gates": {k: {"verdict": "fail", "fails": ["x"], "unmeasured": []} for k in GATES}}
    assert len(flow.read_body({"parts": {"base": {"part": "a.stl"}}}, every, {"exit": 0}, "")["score"]["lacked"]) == len(GATES)       # each gate has an area that owns it
    assert "out of memory" in flow.read_plan(None, {"exit": -9}, "")["placement"]["lacked"][0]["what"]                                  # the box's fault, and said so
    s = flow.read_body({"parts": {"base": {"part": "a.stl"}, "cover": {"error": "no fit"}}}, body, {"exit": 1}, "")
    assert [x["what"] for x in s["design"]["lacked"]] == ["the cover was not delivered: no fit"]
    assert [x["what"] for x in s["score"]["lacked"]] == ["ragged: rim of port", "surface: unmeasured: no STEP"]      # what nobody could read is no pass
