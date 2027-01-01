# ci-group: study
"""The fault set of docs/FIT.md is what it says it is, and the `fit` block never turns a missing answer into a pass."""
import numpy as np
import pytest

pytest.importorskip("trimesh")
m3d = pytest.importorskip("manifold3d")

from loadpath.evals import fits
from loadpath.fitreport import block, tag


def shared(product):
    """mm^3 that any two solids share."""
    s = [m3d.Manifold(m3d.Mesh(np.asarray(b["shape"].vertices, np.float32), np.asarray(b["shape"].faces, np.uint32)))
         for b in product["parts"] + product["components"]]
    assert all(m.status() == m3d.Error.NoError and m.volume() > 0 for m in s)
    return max((a ^ b).volume() for i, a in enumerate(s) for b in s[:i])


@pytest.mark.parametrize("name", fits.GOOD)
def test_nothing_shares_volume_in_a_good_assembly_and_each_part_is_one_piece(name):
    p = fits.GOOD[name]()
    assert shared(p) < 0.01
    assert all(b["shape"].body_count == 1 for b in p["parts"])


@pytest.mark.parametrize("name", fits.FAULTS)
def test_a_fault_that_says_it_clashes_does_and_no_other(name):
    f = fits.FAULTS[name]
    assert (shared(f.make()) > 0.3) == f.clash


def rows(measure, *rs):
    return {"id": measure, "rows": [{"subject": s, "verdict": v, "why": "", **more} for s, v, more in rs]}


def test_only_a_reading_at_the_worst_sizes_is_a_pass():
    ms = [rows("holding", ("cell", "pass", {})), rows("clearance", ("cell along x", "warn", {}), ("cell along y", "pass", {})),
          rows("assembly", ("cell", "pass", {}), ("lid: stays shut", "pass", {})),
          rows("new", ("anything", "unmeasured", {"fit": "room", "part": "cell", "case": "worst"}))]
    for m in ms:
        tag(m, ["case", "lid"], ["case", "lid", "cell"])
    b = block(ms, ["case", "lid"], ["cell"], {"cell": {}})
    assert b["parts"]["cell"] == {"in": "undecided", "seats": "marginal", "held": "pass", "linesUp": "n/a", "room": "undecided", "closes": "n/a"}
    assert b["parts"]["lid"]["closes"] == "undecided" and b["verdict"] == "undecided"
    ms[0]["rows"][0]["verdict"] = "fail"
    assert block(ms, ["case", "lid"], ["cell"], {"cell": {}})["verdict"] == "fail"


def test_a_missing_reading_of_a_part_that_must_have_one_is_undecided():
    b = block([], ["case"], ["cell"], {"cell": {}, "port": {"alignTo": {"opening": "usb"}, "mates": {"toward": "+x"}}})
    assert set(b["parts"]["cell"].values()) == {"undecided", "n/a"}
    assert b["parts"]["port"]["linesUp"] == b["parts"]["port"]["room"] == "undecided"


def test_the_plainest_faults_are_caught():
    r = fits.run(["tray", "no rib on +y", "board 0.3 over its gap", "port 1.5 aside"])
    assert not r["good"][0]["falseAlarms"], r["good"]
    assert all(f["result"] == "caught" for f in r["faults"]), r["faults"]


@pytest.mark.parametrize("along, other, verdict, said", [("x", "tub", "warn", "marginal"), ("x", "tub", "fail", "fail"), ("x", "tub", "pass", "pass"),
                                                         ("y", "tub", "pass", "undecided"), ("x", "ring", "pass", "undecided")])
def test_a_way_no_tighter_than_its_seat_is_as_good_as_the_reading_of_that_seat(along, other, verdict, said):
    way = {"subject": "lid", "verdict": "pass", "fit": "in", "part": "lid", "case": "drawn", "why": "", "room": {"along": "x", "by": ["tub"]}}
    seat = {"subject": "s", "verdict": verdict, "fit": "closes", "part": other, "with": "lid", "case": "worst", "why": "", "along": along}
    b = block([{"id": "assembly", "rows": [way]}, {"id": "seams", "rows": [seat]}], ["tub", "lid"], [], {})
    assert b["parts"]["lid"]["in"] == said
