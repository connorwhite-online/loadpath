# ci-group: resurface
"""viewpose: camera and size from the edges of one picture, against renders whose camera is known."""
import numpy as np
import pytest

pytest.importorskip("embreex")

from loadpath import fastrender, viewpose                # noqa: E402

GREY = (.8, .79, .76)


def _box(L, B, H, corner, rim, draft=0.0):
    """A block with rounded corners and rims whose sides lean in by `draft` degrees."""
    import trimesh
    turn, up = np.linspace(0, 2 * np.pi, 97), np.linspace(0, np.pi / 2, 16)
    P = []
    for s in (1, -1):
        for q in up:
            z = s * (H / 2 - rim + rim * np.sin(q))
            r, out = corner - rim + rim * np.cos(q), np.tan(np.radians(draft)) * (H / 2 - z)
            P += [np.column_stack([sx * (L / 2 - corner + out) + r * np.cos(turn), sy * (B / 2 - corner + out) + r * np.sin(turn), 0 * turn + z])
                  for sx in (-1, 1) for sy in (-1, 1)]
    return trimesh.convex.convex_hull(np.vstack(P))


def _picture(mesh, path, el, az, fov):
    """Render it; returns fov across the longer side, degrees."""
    fastrender.render([(mesh, GREY)], str(path), size=(1200, 900), view=(el, az), fov=fov, threads=2, quality="preview")
    return np.degrees(2 * np.arctan(4 / 3 * np.tan(np.radians(fov / 2))))


@pytest.mark.parametrize("draft", [0.0, 1.0])
def test_a_box_gives_the_camera_and_the_lens(tmp_path, draft):
    fov = _picture(_box(80, 52, 30, 10, 3, draft), tmp_path / "p.png", 33, 40, 28)
    cam = viewpose.read_camera(tmp_path / "p.png")
    assert cam["from"] == "edges"
    for k, true in dict(el=33, az=40, fov=fov).items():
        off, sd = abs(np.degrees(cam[k]) - true), np.degrees(cam["sigma"][k])
        assert off < 3 * sd and off < 1.5, (k, off, sd)
    assert cam["box"][0] == 1.0 and 0.5 < cam["box"][1] < 0.75


def test_a_round_body_gives_the_height_and_says_the_lens_is_loose(tmp_path):
    import trimesh
    a = np.linspace(0, np.pi / 2, 24)
    p = [(0, 0), (26, 0), *np.column_stack([26 + 4 * np.sin(a[1:]), 4 - 4 * np.cos(a[1:])]), *np.column_stack([26 + 4 * np.cos(a), 16 + 4 * np.sin(a)]),
         (13, 20), (13, 17), (0, 17)]
    fov = _picture(trimesh.creation.revolve(np.array(p), sections=256), tmp_path / "p.png", 38, 0, 24)
    cam = viewpose.read_camera(tmp_path / "p.png")
    assert cam["from"] == "rings" and cam["az"] is None
    assert abs(np.degrees(cam["el"]) - 38) < 3 * np.degrees(cam["sigma"]["el"]) < 15
    assert abs(np.degrees(cam["fov"]) - fov) < 3 * np.degrees(cam["sigma"]["fov"])
    assert cam["sigma"]["fov"] > 3 * cam["sigma"]["el"]


def test_a_plain_ball_is_refused(tmp_path):
    import trimesh
    _picture(trimesh.creation.icosphere(5, 20.0), tmp_path / "p.png", 30, 0, 24)
    with pytest.raises(ValueError, match="cannot be read"):
        viewpose.read_camera(tmp_path / "p.png")


def test_the_box_round_an_outline():
    from scipy.spatial import ConvexHull
    size = np.array([1.0, 0.72, 0.69])
    X = np.stack(np.meshgrid(*[[-.5, .5]] * 3), -1).reshape(-1, 3) * size
    for az in (-85, 35):                                          # nearly end on, the lens stands between two faces and sees neither
        A, t = viewpose._axes(np.radians(az), np.radians(21), 0.0), np.tan(np.radians(19))
        Q = X @ A
        P = Q[:, :2] / (1.2 / t - Q[:, 2:]) / t
        np.testing.assert_allclose(viewpose._box(A, t, P[ConvexHull(P).vertices]), size, rtol=1e-6)


def test_size_from_a_usbc_opening():
    cam = {"az": np.radians(-55), "el": np.radians(30), "roll": 0.0, "fov": np.radians(26), "size": (1600, 1200)}
    A, t = viewpose._axes(cam["az"], cam["el"], 0.0), np.tan(cam["fov"] / 2)

    def seen(w, h):
        Q = np.array([[-w / 2, -28, 3], [w / 2, -28, 3], [w / 2, -28, 3 + h], [-w / 2, -28, 3 + h]]) @ A
        return Q[:, :2] / (400 - Q[:, 2:]) / t * 800 * [1, -1] + [800, 600]

    s = viewpose.usbc_scale(seen(9.44, 3.66), cam)                # the multisensor's own port
    assert abs(s["length"] - 9.44) < s["sigma"]
    np.testing.assert_allclose(s["mark"], [seen(9.44, 3.66)[[0, 3]].mean(0), seen(9.44, 3.66)[[1, 2]].mean(0)])
    with pytest.raises(ValueError, match="as wide as high"):
        viewpose.usbc_scale(seen(9, 9), cam)
