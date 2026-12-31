"""The published flow and heat cases (loadpath/evals/published/flow, heat): the models rebuild the geometry their source
states, the cheap ones land where the docs say, and the runs that take minutes are read from the committed results.

    python3 -m pytest -q tests/test_published_flow.py
"""
# ci-group: study
import json

import numpy as np
import pytest

from loadpath.evals.published import run, schema
from loadpath.evals.published.flow import models as flow
from loadpath.evals.published.heat import models as heat


def _data(category, name):
    return schema.load(schema.ROOT / category / f"{name}.json")


def _rows(category, name):
    return json.loads((schema.ROOT / "results" / category / f"{name}.json").read_text())


def test_every_flow_and_heat_model_is_used():
    for category, models in (("flow", flow.MODELS), ("heat", heat.MODELS)):
        assert {schema.load(p)["model"] for p in schema.paths(category)} == set(models)


@pytest.mark.parametrize("category", ["flow", "heat"])
def test_committed_results_cover_every_measured_case(category):
    for p in schema.paths(category):
        d = schema.load(p)
        due = {(s["id"], q) for s in d["specimens"] if not (s.get("unmatched") or d.get("unmatched"))
               for q in s["measured"]}
        got = _rows(category, p.stem)
        assert {(r["specimen"], r["quantity"]) for r in got["rows"]} == due and not got["errors"], p.stem
        value = {(s["id"], q): m["value"] for s in d["specimens"] for q, m in s["measured"].items()}
        assert all(r["measured"] == value[r["specimen"], r["quantity"]] for r in got["rows"]), p.stem


def test_the_step_channel_is_the_drawn_one():
    c = _data("flow", "backward-step-armaly-1983")["common"]
    fluid, n_in, n_up = flow.step_channel(c, 12)
    inlet, tall = fluid[0].sum(), fluid[-1].sum()
    assert inlet == n_in and tall == n_in + 12
    assert tall / inlet == pytest.approx(10.1 / 5.2, rel=0.02)
    assert not fluid[:, -1].any()                                    # the wall between one period and the next


def test_reattachment_is_where_the_wall_flow_turns_and_not_the_corner_eddy():
    u = np.ones((130, 4, 1))
    u[10:15, 0] = 0.1                                                # corner eddy, turning with the stream
    u[15:46, 0] = -0.2
    assert flow.reattachment(u, 10, 10) == pytest.approx(3.55 + 0.1 / 6, abs=0.02)
    assert flow.reattachment(np.ones((130, 4, 1)), 10, 10) is None


def test_a_louvred_fin_does_not_leak_and_keeps_the_air_it_should():
    from scipy import ndimage

    d = _data("flow", "louvred-fin-achaichia-cowell-1988")
    c = {**d["common"], **d["specimens"][0]}
    air = flow.louvred_fin(c, 0.04)[:, :, 0]
    assert air.shape == (1040, 50)
    assert 1 - air.mean() == pytest.approx(0.08 / c["finPitch"], rel=0.1)      # two cells of 0.04 mm in 2.02
    # each louvre is one unbroken strip: 3 flats joined to their half louvres, and 10 whole louvres a bank
    solid = np.tile(~air, (1, 3))
    lab, n = ndimage.label(solid)
    whole = {int(lab[i, j]) for i, j in np.argwhere(solid[:, 50:100]) + [0, 50]}
    assert len(whole) == 3 + 2 * 10


def test_the_still_air_plate_carries_its_data_within_the_scatter_stated():
    d = _data("heat", "vertical-plate-air")
    r = np.array([run.compare(s, heat.vertical_plate(d, s))[0]["ratio"] for s in d["specimens"]])
    assert 0.80 < r.min() and r.max() < 1.30 and abs(np.median(r) - 1) < 0.1


def test_a_printed_road_cools_as_filmed_for_the_first_second():
    d = _data("heat", "printed-road-seppala-migler-2016")
    t = heat.road_temperatures(d["common"], [0.3, 0.5, 1.0], p=0.1)
    seen = {s["seconds"]: s["measured"] for s in d["specimens"]}
    for i, when in enumerate((0.3, 0.5, 1.0)):
        for k, layer in enumerate(("road", "firstBelow", "secondBelow")):
            assert abs(t[k, i] - seen[when][layer]["value"]) < 8, (when, layer, t[k, i])


def test_cell_flow_gives_its_field():
    from loadpath.flow import cell_flow

    fluid = np.ones((8, 12, 1), bool)
    fluid[:, 0] = False
    p = cell_flow(fluid, 1.0, 0, forces=[1e-5], nu=0.1, cs=0.0, heat=False, fields=True)["points"][0]
    u = p["velocity"][0][4, 1:, 0]
    assert u.mean() == pytest.approx(1.0, rel=0.02) and u.max() == pytest.approx(1.5, rel=0.03)


def test_the_docs_give_the_committed_ranges():
    def span(category, name, quantity):
        r = [x["ratio"] for x in _rows(category, name)["rows"] if x["quantity"] == quantity]
        return round(min(r), 2), round(max(r), 2)

    assert span("flow", "backward-step-armaly-1983", "reattachment") == (0.99, 1.05)
    assert span("flow", "louvred-fin-achaichia-cowell-1988", "frictionFactor") == (0.63, 0.82)
    assert span("flow", "louvred-fin-achaichia-cowell-1988", "stanton") == (1.23, 1.69)
    assert span("heat", "ducted-sink-jonsson-moshfegh-2001", "resistance") == (0.92, 1.20)
    assert span("heat", "ducted-sink-jonsson-moshfegh-2001", "pressureDrop") == (1.75, 4.08)
    assert span("heat", "finned-sink-still-air-mostafavi-2012", "baseRise") == (0.96, 1.88)
    assert span("heat", "finned-sink-still-air-kirincic-2025", "baseRise") == (0.97, 1.04)


def test_a_metal_part_in_still_air_says_its_emissivity_was_assumed():
    from types import SimpleNamespace

    from loadpath.convection import NaturalConvection

    aluminium, plastic = SimpleNamespace(E=70e3, density=2.7), SimpleNamespace(E=2300.0, density=1.24)
    assert "emissivity" in NaturalConvection().warning(aluminium)
    assert NaturalConvection(0.85).warning(aluminium) is None and NaturalConvection().warning(plastic) is None
    assert NaturalConvection().emissivity_for(aluminium) < 0.12
