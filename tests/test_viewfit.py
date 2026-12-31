# ci-group: resurface
"""viewfit: shaded concept pictures of a handheld body to a closed STEP, with no mesh. The body is made of
superellipses with unlike halves, so the fit has no exact answer to land on."""
import numpy as np
import pytest

pytest.importorskip("OCP")

from loadpath import viewfit                              # noqa: E402
from loadpath.evals.surfaces import run, views            # noqa: E402


@pytest.fixture(scope="module")
def grip():
    mesh = views.form("grip")
    return mesh, views.pictures(mesh, width=600)


def test_body_from_pictures(grip, tmp_path):
    mesh, drawn = grip
    off = {}
    for tag, front in (("two", None), ("three", drawn["front"])):
        out = tmp_path / f"{tag}.step"
        rep = viewfit.body_from_views(drawn["side"], drawn["top"], out, length=mesh.extents[2], front=front)
        assert rep["ok"] and rep["closed"]
        assert run.grade(out)["class"] in {"A", "A+"}
        np.testing.assert_allclose(rep["sizeMm"], mesh.extents, atol=2 * rep["limitMm"])      # depth is read, not given
        off[tag] = views.off(out, mesh, n=4000)["rms"]
    # an ellipse is what two views can assume; the front view replaces the assumption
    assert off["two"] < 0.9 and off["three"] < 0.4


def test_jacobian_matches_differences():
    rng = np.random.default_rng(0)
    body = viewfit.Body(4, rng.normal(size=len(viewfit.Body(4).q)))
    t, p = rng.uniform(-1.5, 1.5, 9), rng.uniform(0, np.pi, 9)
    X, J = body.at(t, p, jac=True)
    for i in range(len(body.q)):
        moved = viewfit.Body(4, body.q + 1e-6 * (np.arange(len(body.q)) == i))
        np.testing.assert_allclose((moved.at(t, p) - X) / 1e-6, J[..., i], atol=1e-6)


def test_views_that_cannot_be_one_body_are_refused(grip, tmp_path):
    _, drawn = grip
    out = tmp_path / "no.step"
    with pytest.raises(ValueError, match="not symmetric"):                # the side view is no top view
        viewfit.body_from_views(drawn["side"], drawn["side"], out, length=120)
    with pytest.raises(ValueError, match="disagree"):                     # nor the top a front
        viewfit.body_from_views(drawn["side"], drawn["top"], out, length=120, front=np.rot90(drawn["top"]))
    assert not out.exists()
