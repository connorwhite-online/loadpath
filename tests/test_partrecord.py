"""A part from a parts list says where each figure came from (loadpath/partrecord.py)."""
# ci-group: study
import pytest

from loadpath.partrecord import Figure, Mouth, Part


def test_only_an_assumed_figure_is_listed_as_one():
    p = Part("cell", "LiPo 503035", "pouch-cell", figures={
        "size": Figure([30.0, 35.0, 5.0], "code", "size code TTWWLL"),
        "mass": Figure(0.0105, "assumed", "2.0 g/cm^3, a cell this size")})
    assert p.placeable and [r["what"] for r in p.assumed] == ["mass"]


def test_a_figure_without_a_source_is_refused():
    with pytest.raises(ValueError):
        Figure(0.01, "assumed")
    with pytest.raises(ValueError):
        Figure(0.01, "guess", "somewhere")
    assert Figure(0.01, "given").value == 0.01


def test_a_part_with_no_body_is_not_placeable():
    p = Part("x", "mystery module", "unknown", missing=[{"what": "size", "why": "no size in the list", "ask": "its size, mm"}])
    assert not p.placeable
    assert p.value("mass", 0.0) == 0.0


def test_an_assumed_mouth_is_listed():
    m = Mouth("usb", "-y", [0, 0, 0], [[-1, 0], [1, 0], [0, 1]], source=Figure("faces -y", "assumed", "mid-edge, like most boards"))
    assert Part("b", "board", "dev-board", mouths=[m]).assumed[0]["what"] == "mouth usb"
