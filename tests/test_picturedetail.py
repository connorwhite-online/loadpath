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


def test_a_mark_through_the_last_slot_still_reads_it_whole_and_a_stub_fails(shot):
    """A hand-drawn mark cut the rim of a room sensor's end slots; they were read as stubs and nothing failed (2027-01-02)."""
    import trimesh
    from PIL import Image

    box, slotted, path, camera, at = shot
    fit, im = _Fit(box, camera), Image.open(path).convert("RGB")
    spec, W = _spec(camera), np.array([1200, 900]) / 2
    eye, f = np.array(spec["position"]), np.array(spec["lookAt"]) - np.array(spec["position"])
    f = f / np.linalg.norm(f)
    r = np.cross(f, spec["up"]) / np.linalg.norm(np.cross(f, spec["up"]))
    t = np.tan(np.radians(spec["fov"] / 2)) / 600
    y = box.bounds[0][1]
    slots = [h for h in holes(fit, im) if h["face"] == "-y"]
    z = slots[0]["centre"][2]
    P = np.array([[min(at) - 0.6, y, z - 5], [max(at) + 2, y, z - 5], [max(at) + 2, y, z + 5], [min(at) - 0.6, y, z + 5]]) - eye
    corners = np.column_stack([P @ r, -P @ np.cross(r, f)]) / (P @ f)[:, None] / t + W
    from skimage.draw import polygon2mask
    got = [h for h in holes(fit, im, within=polygon2mask((900, 1200), corners[:, ::-1])) if h["face"] == "-y"]
    assert len(got) == len(at) and np.ptp([h["size"] for h in got], 0).max() < 0.2

    mark = {"vent": corners.tolist()}
    assert missing(slotted, path, spec, grilles=mark)["ok"]
    plug = trimesh.creation.box((2.2, 1, 6), trimesh.transformations.translation_matrix([min(at), y + 0.5, z - 1]))
    res = missing([slotted, plug], path, spec, grilles=mark)
    assert res["share"] < 0.1 and not res["ok"] and res["wrongHoles"]["vent"] > 3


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


def test_two_slots_whose_rims_touch_stay_two():
    """A room sensor's last two slots touched at a stray pixel at each end, and came out as one square hole (2027-01-02)."""
    from scipy import ndimage as ndi

    from loadpath.picturedetail import _barred

    grey, edge = np.full((60, 40), 0.7), np.zeros((60, 40), bool)
    for x in (8, 22):                                                  # two slots 10 wide, 4 of face between
        grey[10:50, x:x + 10] = 0.5
        edge[10:50, [x, x + 9]] = edge[[10, 49], x:x + 10] = True
    edge[[12, 47], 19:21] = True                                       # the touch
    line = ndi.binary_dilation(edge, np.ones((3, 3)))
    assert ndi.label(line, np.ones((3, 3)))[1] == 1
    lab, n = ndi.label(_barred(grey, line, ndi.binary_fill_holes(line), line))
    assert n == 2 and all(q[1].stop - q[1].start <= 11 for q in ndi.find_objects(lab))
    grey[10:50, 18:22] = 0.5                                           # dark all across: one hole with a line in it
    assert ndi.label(_barred(grey, line, ndi.binary_fill_holes(line), line))[1] == 1
