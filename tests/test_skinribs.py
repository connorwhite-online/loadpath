# ci-group: analysis
"""An even wall with sized ribs (skinribs.py) on a small shell with a mount standing off its floor."""
import numpy as np
import pytest

pytest.importorskip("numba")
from loadpath.skinribs import Interior, Ribs, baseline, making, mirrored, size, solid, tallest_rib  # noqa: E402
from loadpath.spec import study_from_dict  # noqa: E402


def _tray(push=60.0, **extra):
    """A 60 x 36 x 14 mm shell open at the top; a pad 4 mm off its floor is pushed down."""
    return {"name": "tray", "material": "pa12", "process": "sls", "minMember": 1.2, "goal": {"safetyFactor": 1.5},
            "designSpace": {"type": "box", "min": [-30, -18, 0], "max": [30, 18, 14]},
            "skin": {"thickness": 1.2, "openings": [
                {"shape": {"type": "box", "min": [-28.8, -16.8, 12.8], "max": [28.8, 16.8, 14.5]}, "inward": "-z",
                 "depth": 0.1}]},
            "preserve": [{"id": "mount-part", "shape": {"type": "box", "min": [-6, -6, 5.2], "max": [6, 6, 6.4]}}],
            "keepOut": [{"id": "part", "body": True, "bore": False, "insertFrom": "+z",
                         "shape": {"type": "box", "min": [-6, -6, 6.4], "max": [6, 6, 10]}}],
            "supports": [{"shape": {"type": "box", "min": [-31, -19, 8], "max": [-28.7, 19, 12]}},
                         {"shape": {"type": "box", "min": [28.7, -19, 8], "max": [31, 19, 12]}}],
            "loadCases": [{"name": "push", "loads": [{"region": "mount-part", "force": [0, 0, -push]}]}],
            "resolution": {"pitch": 0.6}, **extra}


@pytest.fixture(scope="module")
def tray():
    it = Interior(study_from_dict(_tray()), 1.2, 1.2, cell=2.4)
    return it.prepare(it.crossed(it.layout(pitch=9.0)))


def test_the_free_edge_of_a_rib_is_held_to_its_buckling_height():
    # 0.43 pi^2 E / (12 (1 - nu^2)) (t / h)^2 at the returned height is the stress asked for
    h = tallest_rib(1.2, 29.0, 1900.0, 0.39)
    assert 0.43 * np.pi ** 2 * 1900.0 / (12 * (1 - 0.39 ** 2)) * (1.2 / h) ** 2 == pytest.approx(29.0)


def test_the_solid_is_what_the_model_weighed(tray):
    z = [np.full(b["n"], 0.6) for b in tray.bases]
    phi = tray.fill(1.2, z, tray.bases)[0]
    ribs = Ribs(1.2, 1.2, tray.planes, [q.reshape(b["shape"]) for q, b in zip(z, tray.bases)])
    mesh, shut = solid(tray, ribs, pitch=0.36)
    assert mesh.is_watertight and shut < 1.0                       # no pocket closed in behind a rib
    assert mesh.volume == pytest.approx(phi.sum() * tray.model.dv, rel=0.05)
    assert np.allclose(mesh.bounds, [[-30, -18, 0], [30, 18, 14]], atol=1e-6)


def test_gradients_match_a_step(tray):
    rng = np.random.default_rng(0)
    cuts = np.cumsum([b["n"] for b in tray.bases])[:-1]
    x = rng.uniform(0.5, 0.8, sum(b["n"] for b in tray.bases))

    def norm(x):
        r = tray.read(1.2, np.split(x, cuts), tray.bases)
        return r["pnorm"][0][0], r
    v, r = norm(x)
    g = r["jac"][0][1:] / r["pnorm"][0][1]                         # the jacobian is of the norm scaled to the peak
    d = -g / np.linalg.norm(g)
    up, down = norm(x + 2e-3 * d)[0], norm(x - 2e-3 * d)[0]
    assert (up - down) / 4e-3 == pytest.approx(float(g @ d), rel=0.15)
    dv = (norm(x + 2e-3 * d)[1]["volume"] - norm(x - 2e-3 * d)[1]["volume"]) / 4e-3
    assert dv == pytest.approx(float(r["dvolume"][1:] @ d), rel=0.05)


def test_sized_ribs_are_lighter_than_a_grid_of_equal_ones():
    # 150 N: more than the bare wall carries (at 60 N it is enough, and there is nothing for a rib to win)
    it = Interior(study_from_dict(_tray(150.0)), 1.2, 1.2, cell=2.4)
    plain = baseline(it, pitches=(9.0,), walls=(1.0,), steps=3)
    it.prepare(it.crossed(it.layout(pitch=9.0)))
    axes = mirrored(it)
    assert {0, 1} <= set(axes)
    best = size(it, symmetry=axes, iterations=14)
    assert best["worst"] < 1.02 and max(plain["stress"]) <= 1.0
    assert best["mass"] < plain["mass"]


def test_making_follows_the_process():
    from loadpath.dfm_process import LIMITS, RESIN_WALLS

    m = making(study_from_dict(_tray()))
    assert (m["wall"], m["width"], m["draft"]) == (1.2, 1.2, 0.0)
    d = _tray(material="abs", casting={"draw": "+z", "sides": 1, "draft": 1.0})
    d.pop("process")
    m = making(study_from_dict(d))
    assert m["width"] == pytest.approx(LIMITS["moulding"]["rib"][2] * m["wall"]) and m["draft"] == 1.0
    assert RESIN_WALLS["abs"][0] <= m["wall"] <= m["wallMax"] <= RESIN_WALLS["abs"][1]
    assert (m["pull"], m["side"]) == (2, 1)
