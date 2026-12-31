"""The viewer's playback (loadpath/replay.py): which runs it shows, that smoothing
does not thin members, and that it moves evenly and ends on the finished part."""
# ci-group: study
import types

import numpy as np
import trimesh

from loadpath import replay
from loadpath.domain import build_domain
from loadpath.spec import study_from_dict

BAR = {
    "name": "bar", "designSpace": [{"type": "box", "min": [0, 0, 0], "max": [60, 20, 20]}],
    "preserve": [{"id": "a", "shape": {"type": "box", "min": [0, 0, 0], "max": [4, 20, 20]}},
                 {"id": "b", "shape": {"type": "box", "min": [56, 0, 0], "max": [60, 20, 20]}}],
    "supports": [{"region": "a"}], "loadCases": [{"loads": [{"region": "b", "force": [0, 0, -10]}]}],
    "material": "pla", "goal": {"volumeFraction": 0.3}, "resolution": {"pitch": 2.0},
}


def _frame(i, x):
    return {"iteration": i, "compliance": 1.0, "volume": float(x.mean()), "beta": 1.0, "x": x.astype(np.float16)}


def _rods(domain, *at):
    """Rods 6 mm across along the bar, at these (y, z)."""
    c = domain.mesh.elem_centers()
    r = np.min([np.hypot(c[:, 1] - y, c[:, 2] - z) for y, z in at], axis=0)
    return np.where(domain.preserve, 1.0, np.clip(0.5 + (3.0 - r) / domain.pitch, 0, 1))


def _outcome(vf, x, start, mesh=None):
    return types.SimpleNamespace(volume_fraction=vf, xphys=x, report={"start": start}, mesh=mesh)


class _Rec:
    def __init__(self, runs):
        self.runs = runs

    def _frames(self):
        return [r["frames"] for r in self.runs]


def test_playback_shows_the_runs_behind_the_part_and_ends_on_it():
    s = study_from_dict(BAR)
    d = build_domain(s)
    two, one, off = _rods(d, (5, 10), (15, 10)), _rods(d, (5, 10)), _rods(d, (10, 4))
    runs = [{"volumeFraction": v, "frames": [_frame(1, np.maximum(x, two)), _frame(2, x)]}
            for v, x in ((0.4, two), (0.1, off), (0.2, one))]
    bar = trimesh.creation.box(bounds=[[0, 2, 7], [60, 8, 13]])
    outs = [_outcome(0.4, two, "cold"), _outcome(0.1, off, "warm from 0.400"),
            _outcome(0.2, one, "warm from 0.400", bar)]
    assert replay.chain(outs, replay.attempts(_Rec(runs)), 2) == [0, 2]
    h = replay.payload(s, _Rec(runs), outs, 2, part=0, frames=24)
    assert (h["runs"], h["skipped"]) == (2, 1)
    f = h["frames"]
    assert f[-1]["part"] == 0 and f[-1]["finishing"] and all("part" not in q for q in f[:-1])
    assert all(q["mesh"] is not None for q in f)
    # no vertex thrown clear of the design space by the smoothing
    assert all(np.min(q["mesh"]["p"]["lo"]) > -1.5 and np.all(np.array(q["mesh"]["p"]["hi"]) < [61.5, 21.5, 21.5])
               for q in f)


def test_smoothing_keeps_a_thin_member_its_size():
    s = study_from_dict(BAR)
    d = build_domain(s)
    c = replay._Canvas(s, d)
    m = c.mesh(c.of_density(_rods(d, (10, 10))))
    ring = m.section(plane_origin=[30, 0, 0], plane_normal=[1, 0, 0])
    size = np.ptp(ring.vertices, axis=0)[1:]
    assert len(m.split(only_watertight=False)) == 1
    assert np.all(np.abs(size - 6.0) < 0.5), size


def test_a_fraction_run_again_cold_is_its_own_attempt():
    s = study_from_dict(BAR)
    d = build_domain(s)
    bad, good = _rods(d, (10, 4)), _rods(d, (5, 10))
    f = [_frame(1, bad), _frame(2, bad), _frame(1, good), _frame(2, good), _frame(1, good)]
    for q, b in zip(f, (4.0, 32.0, 4.0, 32.0, 32.0)):   # the last goes on from the one before
        q["beta"] = b
    runs = replay.attempts(_Rec([{"volumeFraction": 0.2, "frames": f}]))
    assert [len(r["frames"]) for r in runs] == [2, 3]
    assert replay.chain([_outcome(0.2, good, "cold (the warm start came out thin)")], runs, 0) == [1]


def test_a_grey_member_is_drawn_whole():
    """A design still at 0.4 density is drawn at its own volume, not as nothing."""
    d = build_domain(study_from_dict(BAR))
    x = np.where(d.preserve, 1.0, 0.4 * _rods(d, (10, 10)))
    c = replay._Canvas(study_from_dict(BAR), d)
    assert len(c.mesh(c.of_density(x)).split(only_watertight=False)) == 1


def test_a_strut_of_single_cells_stays_in_one_piece():
    """A one-cell strut that steps sideways, its cells touching at edges and corners only."""
    d = build_domain(study_from_dict(BAR))
    i = np.floor((d.mesh.elem_centers() - d.origin) / d.pitch).astype(int)
    step = np.abs((i[:, 0] + 4) % 12 - 6)       # climbs and falls a cell each cell along
    x = np.where(d.preserve | ((i[:, 1] == step + 2) & (i[:, 2] == step + 2)), 1.0, 0.0)
    c = replay._Canvas(study_from_dict(BAR), d)
    assert len(c.mesh(c.of_density(x)).split(only_watertight=False)) == 1


def test_a_run_records_and_replay_draws_it_later(tmp_path):
    """`run` leaves the playback undrawn; `loadpath replay OUT` puts it in the page, ending on the finished part."""
    import json
    import re

    from loadpath.__main__ import main

    study = tmp_path / "study.json"
    study.write_text(json.dumps({**BAR, "maxIterations": 12, "material": "pa12", "process": "sls", "goal": {**BAR["goal"], "confirm": "voxel"}}))
    out = tmp_path / "out"

    def data():
        return json.loads(re.search(r'id="loadpath-data">(.*?)</script>', (out / "viewer.html").read_text(), re.S).group(1))

    assert main(["run", str(study), "--out", str(out), "--no-render", "--no-bundle"]) == 0
    before = data()
    assert before["history"] is None and before["recorded"]
    assert main(["replay", str(out)]) == 0
    after = data()
    assert after["parts"] == before["parts"]
    assert after["history"]["frames"][-1]["part"] == 0 and len(after["history"]["frames"]) > 8
    assert main(["replay", str(tmp_path)]) == 2
