# ci-group: resurface
"""What a picture shows inside the outline: lines a result lacks, and small holes read back from a render."""
import numpy as np
import pytest

pytest.importorskip("embreex")

from loadpath import fastrender  # noqa: E402
from loadpath.evals import oneshot as bench  # noqa: E402
from loadpath.picturedetail import holes, missing  # noqa: E402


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


def test_a_grille_the_result_leaves_out_is_missed(shot):
    box, slotted, path, camera, _ = shot
    whole, bare = missing(slotted, path, _spec(camera)), missing(box, path, _spec(camera))
    assert whole["ok"] and whole["share"] < 0.03
    assert not bare["ok"] and bare["missingMm"] > 60                   # six slots, 18 mm round each, foreshortened


def test_slots_are_read_back_from_the_picture(shot):
    from PIL import Image

    box, _, path, camera, at = shot

    class Fit:                                                   # the body as it is: only the reading of holes is asked here
        def on_skin(self, uv):
            c = _spec(camera)
            eye, f = np.array(c["position"]), np.array(c["lookAt"]) - c["position"]
            f = f / np.linalg.norm(f)
            r = np.cross(f, c["up"])
            r /= np.linalg.norm(r)
            t = np.tan(np.radians(c["fov"] / 2)) / 600
            D = f + t * ((uv[:, :1] - 600) * r - (uv[:, 1:] - 450) * np.cross(r, f))
            i = box.ray.intersects_first(np.tile(eye, (len(uv), 1)), D)
            if (i < 0).any():
                raise ValueError("off")
            s = ((box.triangles_center[i] - eye) * box.face_normals[i]).sum(1) / (D * box.face_normals[i]).sum(1)
            return eye + D * s[:, None], box.face_normals[i]

    got = sorted((h for h in holes(Fit(), Image.open(path).convert("RGB")) if h["face"] == "-y"), key=lambda h: h["centre"][0])
    assert np.allclose([h["centre"][0] for h in got], at, atol=0.3)
    assert np.allclose([h["size"] for h in got], [2, 8], atol=0.7) and all(h["round"] == 1 for h in got)
