# ci-group: resurface
"""What a picture shows inside the outline: lines a result lacks, and small holes read back from a render."""
import numpy as np
import pytest

pytest.importorskip("embreex")

from loadpath import fastrender  # noqa: E402
from loadpath.evals import oneshot as bench  # noqa: E402
from loadpath.picturedetail import groove, holes, missing  # noqa: E402


@pytest.fixture(scope="module")
def shot(tmp_path_factory):
    """A 60 x 40 x 20 mm rounded box with a row of six 2 x 8 mm slots in its front, drawn once."""
    import manifold3d as m3
    import trimesh
    from shapely.geometry import LineString

    box = trimesh.creation.box((60, 40, 20))
    solid = lambda t: m3.Manifold(m3.Mesh(np.asarray(t.vertices, np.float32), np.asarray(t.faces, np.uint32)))  # noqa: E731
    cut = solid(box)
    at = np.arange(6) * 5.0 - 12.5
    for x in at:
        slot = trimesh.creation.extrude_polygon(LineString([(x, -3), (x, 3)]).buffer(1.0), 6)
        slot.apply_transform([[1, 0, 0, 0], [0, 0, 1, -23], [0, 1, 0, 0], [0, 0, 0, 1]])
        if slot.volume < 0:
            slot.invert()
        cut = cut - solid(slot)
    r = cut.to_mesh()
    slotted = trimesh.Trimesh(r.vert_properties[:, :3], r.tri_verts)
    camera, _, px = bench._camera(*box.bounds, (25, -65))
    path = str(tmp_path_factory.mktemp("shot") / "r.png")
    fastrender.render([(slotted, (.7, .7, .7))], path, size=(1200, 900), fov=bench.FOV, camera=camera, threads=2)
    return box, slotted, path, camera, at


def _spec(camera):
    eye, look, up = (list(map(float, v)) for v in camera)
    return {"position": eye, "lookAt": look, "up": up, "fov": float(np.degrees(2 * np.arctan(np.tan(np.radians(bench.FOV / 2)) * 4 / 3))), "width": 1200, "height": 900}


class _Fit:
    """The body as it is, where `PictureFit` would have it: only the reading of its details is asked here."""

    def __init__(self, box, camera):
        self.box, self.c, self.scene, self.x = box, _spec(camera), self, None
        self.slab, self.half, self.frame = self, 1.0, lambda x: None

    def skin(self):
        return (self.box.vertices,)

    def hit(self, fr, uv, fine):
        eye = np.array(self.c["position"])
        f = np.array(self.c["lookAt"]) - eye
        f = f / np.linalg.norm(f)
        r = np.cross(f, self.c["up"])
        r /= np.linalg.norm(r)
        t = np.tan(np.radians(self.c["fov"] / 2)) / 600
        D = f + t * ((uv[:, :1] - 600) * r - (uv[:, 1:] - 450) * np.cross(r, f))
        i = self.box.ray.intersects_first(np.tile(eye, (len(uv), 1)), D)
        s = ((self.box.triangles_center[i] - eye) * self.box.face_normals[i]).sum(1) / (D * self.box.face_normals[i]).sum(1)
        return i >= 0, eye + D * s[:, None], self.box.face_normals[i]

    def on_skin(self, uv):
        ok, P, n = self.hit(None, np.asarray(uv, float), 0)
        if not ok.all():
            raise ValueError("off the product")
        return P, n


def test_a_grille_the_result_leaves_out_is_missed(shot):
    box, slotted, path, camera, _ = shot
    whole, bare = missing(slotted, path, _spec(camera)), missing(box, path, _spec(camera))
    assert whole["ok"] and whole["share"] < 0.03
    assert not bare["ok"] and bare["missingMm"] > 60                   # six slots, 18 mm round each, foreshortened


def test_slots_are_read_back_from_the_picture(shot):
    from PIL import Image

    box, _, path, camera, at = shot

    got = sorted((h for h in holes(_Fit(box, camera), Image.open(path).convert("RGB")) if h["face"] == "-y"), key=lambda h: h["centre"][0])
    assert np.allclose([h["centre"][0] for h in got], at, atol=0.3)
    assert np.allclose([h["size"] for h in got], [2, 8], atol=0.7) and all(h["round"] == 1 for h in got)


def test_a_joint_lines_groove_has_the_width_the_picture_shows(tmp_path):
    import trimesh
    from PIL import Image

    box = trimesh.creation.box((60, 40, 20))
    ring = trimesh.creation.box((70, 50, 1.6)).difference(trimesh.creation.box((57, 37, 3)), engine="manifold").apply_translation([0, 0, 2])
    camera, _, px = bench._camera(*box.bounds, (25, -65))
    for name, body in (("cut", box.difference(ring, engine="manifold")), ("plain", box)):
        fastrender.render([(body, (.7, .7, .7))], str(tmp_path / f"{name}.png"), size=(1200, 900), fov=bench.FOV, camera=camera, threads=2)
    marked = px(np.array([[x, -20, 2.1] for x in np.linspace(-22, 22, 6)]))
    read = {n: groove(_Fit(box, camera), Image.open(tmp_path / f"{n}.png").convert("RGB"), marked, 2, 2.1) for n in ("cut", "plain")}
    assert np.allclose(read["cut"], [1.2, 2.8], atol=0.25) and read["plain"] is None
