"""
# ci-group: fitting
What a plug does to a product (loadpath/connectors.py): every connector's cases, their directions and balance, and a brief that names each one.
`--study` plans that brief too: on 2026-12-31 its 28 cases linted and balanced, in 4 minutes on a busy machine.
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from loadpath.connectors import CONNECTORS, connector_cases  # noqa: E402

HOLD = {"region": "hand"}


@pytest.mark.parametrize("kind", list(CONNECTORS))
def test_the_hand_takes_all_the_plug_gives(kind):
    c = CONNECTORS[kind]
    cases, _ = connector_cases(kind, region="r", mouth=[1, 2, 3], out=[0, -1, 0], wide=[1, 0, 0], hold=HOLD, abuse=bool(c.get("wrench")))
    by = {k["name"][len(kind) + 1:]: k for k in cases}
    assert {"insert", "withdraw"} <= set(by) and ("side-thin" in by) == bool(c.get("side"))
    for k in cases:
        assert np.allclose(sum(np.asarray(q["force"]) for q in k["loads"]), 0, atol=2e-3), k
    assert by["insert"]["loads"][0]["force"] == [0.0, c["insert"], 0.0] and by["withdraw"]["loads"][0]["force"] == [0.0, -c["withdraw"], 0.0]
    if c.get("side"):
        assert by["side-wide"]["loads"][0]["force"] == [c["side"]["wide"], 0.0, 0.0] and by["side-wide"]["loads"][0]["at"] == [1.0, 2.0 - c["lever"], 3.0]


def test_every_figure_says_where_it_is_from():
    for k, c in CONNECTORS.items():
        assert len(c["source"]) > 20
        assert k.startswith("usb") or c["url"].startswith("https://"), k
        assert c.get("side") or "no side force published" in c["source"], k           # none is made up
    assert CONNECTORS["hdmi-c"]["assumed"] == ["withdraw"]


def test_the_brief_and_the_openings_know_the_same_names():
    from loadpath.portopenings import connectors
    from loadpath.schema import schema
    s = json.dumps(schema("enclosure"))
    assert all(f'"{k}"' in s for k in CONNECTORS)
    assert set(connectors()) <= set(CONNECTORS)


def brief(kinds):
    from test_enclosure import product
    b = product()
    b["loads"] = {"connector": [{"component": "conn", "type": k, "name": k} for k in kinds]}
    return b


def test_a_brief_with_each_of_them_lints():
    from loadpath.schema import lint
    assert not [x for x in lint(brief(CONNECTORS), "enclosure") if x["level"] == "error"]
    assert [x for x in lint(brief(["hdmi-e"]), "enclosure") if x["level"] == "error"]


def studies():
    """Minutes, so not a test: `python3 tests/test_connectors.py --study` plans a brief with every connector on one socket and adds up its study's cases."""
    from loadpath.enclosure import enclosure
    from loadpath.schema import lint
    from test_enclosure import _DIR
    st = enclosure(brief(CONNECTORS), _DIR, tempfile.mkdtemp())["study"]
    assert not [x for x in lint(st, "study") if x["level"] == "error"], lint(st, "study")
    cs = {q["name"]: q["loads"] for q in st["loadCases"]}
    for k, c in CONNECTORS.items():
        assert {n for n in cs if n.rsplit("-side", 1)[0] == k and "side" in n} == ({f"{k}-side-thin", f"{k}-side-wide"} if c.get("side") else set())
        assert cs[f"{k}-insert"][0]["force"] == [0.0, c["insert"], 0.0] and cs[f"{k}-insert"][0]["region"] == "mount-board"
        assert cs[f"{k}-withdraw"][0]["force"] == [0.0, -c["withdraw"], 0.0]
    for n, loads in cs.items():
        assert np.allclose(sum(np.asarray(q["force"]) for q in loads), 0, atol=2e-3), n
    assert all(q["maxTravel"] > 0 for q in st["goal"]["clearances"])
    print(f"{len(cs)} cases of {len(CONNECTORS)} connectors: every one lints and its forces add up to nothing")


if __name__ == "__main__":
    studies() if "--study" in sys.argv else sys.exit(pytest.main([__file__, "-q"]))
