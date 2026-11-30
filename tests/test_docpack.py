"""docpack: BOM, steps, wiring, guide and hero script from a manifest of real
meshes (boxes stand in for parts here). No three.js or Blender needed."""
import json
import os
import tempfile

import numpy as np
import trimesh

from loadpath import docpack as d


def _manifest(tmp):
    for name, size, at in (("base", (60, 40, 10), (0, 0, 0)), ("servo", (20, 12, 25), (0, 0, 17.5)),
                           ("arm", (10, 10, 40), (0, 0, 50))):
        b = trimesh.creation.box(size)
        b.apply_translation(at)
        b.export(os.path.join(tmp, name + ".stl"))
    return {"name": "Toy", "parts": [
        {"id": "base", "name": "Base", "kind": "printed", "mesh": "base.stl", "material": "pla"},
        {"id": "arm", "name": "Arm", "kind": "printed", "mesh": "arm.stl", "material": "pla", "mass_g": 5.0},
        {"id": "servo", "name": "Servo", "kind": "purchased", "mesh": "servo.stl", "qty": 1, "unitCostCents": 673},
        {"id": "m3", "name": "M3x8", "kind": "fastener", "diameter": 3, "length": 8, "qty": 6}],
        "steps": [{"title": "Base", "parts": ["base"]},
                  {"title": "Servo", "parts": ["servo"], "axis": [0, 0, -1], "fasteners": [{"id": "m3", "qty": 4, "into": "base"}]},
                  {"title": "Arm", "parts": ["arm"], "fasteners": [{"id": "m3", "qty": 2, "into": "servo"}]}],
        "wiring": {"root": "psu", "nodes": [
            {"id": "psu", "ports": [{"id": "out", "volts": 12}]},
            {"id": "ad", "ports": [{"id": "dc", "volts": 12}, {"id": "bus"}]},
            {"id": "s1", "ports": [{"id": "a"}]}],
            "links": [{"a": "psu.out", "b": "ad.dc", "kind": "power"}, {"a": "ad.bus", "b": "s1.a", "kind": "bus"}]}}


def test_bom_mass_and_counts():
    with tempfile.TemporaryDirectory() as tmp:
        m = d.load(_manifest(tmp), tmp)
        assert d.check(m)["errors"] == []
        b = d.bom(m)
        base = b["sections"]["printed"][0]
        assert abs(base["mass_g"] - 60 * 40 * 10 / 1000 * 1.24) < 0.05       # volume x PLA density, labelled an upper bound
        assert "upper bound" in base["massSource"]
        assert b["sections"]["printed"][1]["massSource"] == "given"
        assert b["totals"]["purchasedCostCents"] == 673
        assert {l["name"] for l in d.bom_lines(b)} == {"Servo", "M3x8"}


def test_check_catches_what_a_guide_would_get_wrong():
    with tempfile.TemporaryDirectory() as tmp:
        raw = _manifest(tmp)
        raw["steps"][1]["fasteners"][0]["qty"] = 3                     # BOM says 6, steps use 3 + 2
        raw["steps"][2]["fasteners"][0]["into"] = "arm"                # fastens into the part being added: allowed
        raw["steps"][0], raw["steps"][1] = raw["steps"][1], raw["steps"][0]     # servo before the base it bolts to
        raw["wiring"]["nodes"][2]["ports"][0]["volts"] = 5
        raw["wiring"]["links"][1]["kind"] = "power"
        raw["wiring"]["nodes"][1]["ports"][1]["volts"] = 12
        e = "\n".join(d.check(d.load(raw, tmp))["errors"])
        assert "not built yet" in e and "BOM says 6, steps use 5" in e and "rails differ" in e


def test_explode_follows_the_axis_and_is_marked_when_derived():
    with tempfile.TemporaryDirectory() as tmp:
        sl = d.steps(d.load(_manifest(tmp), tmp))
        assert sl[1]["explodeBy"]["servo"] == "axis" and sl[1]["explode"]["servo"][2] > 0     # pulled out opposite the travel
        assert sl[2]["explodeBy"]["arm"] == "derived"                                         # no axis given: say so
        assert sl[2]["cumulativeFasteners"]["m3"] == 6 and sl[2]["before"] == ["base", "servo"]


def test_write_all_without_three_js():
    with tempfile.TemporaryDirectory() as tmp:
        m = d.load(_manifest(tmp), tmp)
        out = os.path.join(tmp, "out")
        w = d.write_all(m, out, render=True, backend="mpl", pdf=False)
        for f in ("bom.md", "bom.csv", "bom.json", "wiring.svg", "guide.html", "hero.py"):
            assert os.path.getsize(w[f]) > 100, f
        from PIL import Image
        im = np.asarray(Image.open(os.path.join(out, "steps", "03.png")).convert("RGB")).astype(int)
        assert np.ptp(im, axis=2).max() < 4 and (im.min() < 60) and (im > 250).mean() > 0.5      # black-and-white line art
        assert os.path.exists(os.path.join(out, "overview.png")) and os.path.exists(os.path.join(out, "finished.png"))
        assert "<svg" in open(w["wiring.svg"]).read() and "3x" not in open(w["guide.html"]).read()[:10]
        compile(open(w["hero.py"]).read(), "hero.py", "exec")


def test_wiring_from_kicad_netlist():
    net = '''(export (version "E") (components
      (comp (ref "J1") (value "PWR")) (comp (ref "U1") (value "MCU")))
      (nets (net (code "1") (name "+12V") (node (ref "J1") (pin "1")) (node (ref "U1") (pin "3")))
            (net (code "2") (name "GND") (node (ref "J1") (pin "2")) (node (ref "U1") (pin "4")))))'''
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "a.net")
        open(p, "w").write(net)
        w = d.from_kicad_netlist(p)
        assert {n["id"] for n in w["nodes"]} == {"J1", "U1"}
        kinds = {l["net"]: l["kind"] for l in w["links"]}
        assert kinds == {"+12V": "power", "GND": "gnd"}
        assert next(n for n in w["nodes"] if n["id"] == "U1")["ports"][0]["volts"] == 12.0
        assert "<svg" in d.wiring_svg(w)


def test_index_import_never_guesses_a_kind():
    parts = d.parts_from_index([{"file": "010_Servo.stl", "name": "STS3215 Servo"}, {"file": "103_Base.stl", "name": "Base"}],
                               "meshes", {"servo": "purchased"})
    assert [p["kind"] for p in parts] == ["purchased", "unclassified"]


def test_skill_ships_and_cli_guide_topic():
    from loadpath.mcp_server import guide
    text = guide("docs")
    assert "nothing guessed" in text.lower()
    assert os.path.exists(os.path.join(os.path.dirname(d.__file__), "skills", "ship-documentation", "SKILL.md"))


def test_plugin_skills_match_the_packaged_ones():
    """The Claude Code plugin lists skills/<name>/SKILL.md from the repo root; they are copies of the packaged
    files (loadpath/SKILL.md, loadpath/skills/*/SKILL.md): edit those, then `cp` here."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pairs = {"loadpath": "loadpath/SKILL.md", "ship-documentation": "loadpath/skills/ship-documentation/SKILL.md"}
    for name, src in pairs.items():
        assert open(os.path.join(root, "skills", name, "SKILL.md")).read() == open(os.path.join(root, src)).read(), name
    meta = json.load(open(os.path.join(root, ".claude-plugin", "plugin.json")))
    assert meta["name"] == "loadpath" and json.load(open(os.path.join(root, ".claude-plugin", "marketplace.json")))["plugins"]


if __name__ == "__main__":
    for fn in (test_bom_mass_and_counts, test_check_catches_what_a_guide_would_get_wrong,
               test_explode_follows_the_axis_and_is_marked_when_derived, test_write_all_without_three_js,
               test_wiring_from_kicad_netlist, test_index_import_never_guesses_a_kind, test_skill_ships_and_cli_guide_topic, test_plugin_skills_match_the_packaged_ones):
        fn()
        print("PASS", fn.__name__)
