"""The published antennas (loadpath/evals/published/rf): what is read off a curve against a circuit with a known answer,
every brief on its grid with no conductor lost, and the committed readings against the datasets they came from.

    python3 -m pytest -q tests/test_published_rf.py
"""
# ci-group: antenna
import json

import numpy as np
import pytest

from loadpath import antenna as ant
from loadpath.evals.published import schema
from loadpath.evals.published.rf.models import read

PATHS = schema.paths("rf")
SPECIMENS = [(p, s["id"]) for p in PATHS for s in schema.load(p)["specimens"]]


def test_a_parallel_circuit_reads_its_own_resonance_and_bandwidth():
    f = np.linspace(2000, 3000, 801)
    f0, q = 2443.7, 12.0
    z = 50.0 / (1 + 1j * q * (f / f0 - f0 / f))
    got = read(f, (z - 50) / (z + 50), z)
    assert got["dip1"] == pytest.approx(f0, abs=0.2) and got["resistancePeak"] == pytest.approx(f0, abs=0.2)
    # Re z is half its peak where q |f/f0 - f0/f| = 1, and |S11| = x / sqrt(4 + x^2) is -10 dB at x = 2/3
    assert got["resistanceWidth"] == pytest.approx(f0 / q, rel=1e-3)
    assert got["bandwidth"] == pytest.approx(f0 / q * 2 / 3, rel=1e-3)


def test_a_band_that_runs_off_the_sweep_has_no_upper_edge():
    f = np.linspace(1000, 2000, 401)
    s11 = np.where(f < 1500, 0.9 - 0.8 * (f - 1000) / 500, 0.1 + 0.1 * (f - 1500) / 500) + 0j
    got = read(f, s11, 50 * (1 + s11) / (1 - s11))
    assert "bandUpper" not in got and got["bandwidth"] == pytest.approx(2000 - got["bandLower"])


def test_four_kinds_of_antenna_are_measured():
    assert len({schema.load(p)["family"] for p in PATHS}) >= 4


@pytest.mark.parametrize("path,sid", SPECIMENS, ids=[f"{p.stem}/{s}" for p, s in SPECIMENS])
def test_every_conductor_is_on_the_grid(path, sid):
    brief = next(s for s in schema.load(path)["specimens"] if s["id"] == sid)["brief"]
    res = brief.get("resolution") or {}
    scene = ant.scene_from_brief(brief)
    scene.build(fine=res.get("copper", 0.5), body=res.get("body", 1.0))
    for body in brief.get("radiator", []):
        assert (scene.label == scene.names.index(body["name"])).any(), body["name"]


def test_a_metal_sheet_the_grid_cannot_hold_is_refused():
    """0.4 mm of metal centred on the port's grid line: at 0.5 mm copper both faces lose their lines, and the disc of
    the monopole used to vanish from the solve without a word."""
    path = next(p for p in PATHS if p.stem.startswith("disc"))
    scene = ant.scene_from_brief(schema.load(path)["specimens"][0]["brief"])
    with pytest.raises(ValueError, match="'disc' is thinner than the grid"):
        scene.build(fine=0.5, body=1.0)


def test_the_inverted_f_is_the_design_notes():
    """The outline taken from the board's files against the dimension table in the note (antenna.ifa_ti_dn007)."""
    d = schema.load(next(p for p in PATHS if p.stem.startswith("inverted-f")))
    outline = np.array(d["specimens"][0]["brief"]["board"]["top"][0])
    table = np.vstack(ant.ifa_ti_dn007()["copper"][:1])
    assert np.ptp(outline[:, 0]) == pytest.approx(np.ptp(table[:, 0]), abs=0.2)


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.stem)
def test_committed_readings_belong_to_the_dataset(path):
    d = schema.load(path)
    r = json.loads((schema.ROOT / "results" / "rf" / path.name).read_text())
    want = {(s["id"], q): m["value"] for s in d["specimens"] for q, m in s["measured"].items()}
    assert {(x["specimen"], x["quantity"]): x["measured"] for x in r["rows"]} == want and not r["errors"]
