"""Surfaces with no drawn original: an optimized part and a generated exterior.

`fields`: an optimizer's density field, the 3D bridge the benchmarks already
carry (benchmarks/reference/bridge-3d.top3d.npz), 2 mm cells, taken as the
smooth level surface that holds the field's own volume (at half density its
thin members come apart). `exteriors`: a skin loadpath grows from
a study (the drone canopy). Both go through the `loadpath surface` route a
user runs. `<exterior>-fair` is the same study with `shroud.form: "fair"`,
graded as the exact STEP it writes itself, openings cut. Beside the edge grades, the face count says what the smoothness
cost: fewer faces at the same tolerance is the better surface. Paths are
relative to the checkout. About five minutes on four cores.

A bigger part shows more and costs too much here: the robot arm's gripper
finger (genus 8, 1174 faces) took over ten minutes and its grade ran a
15 GB machine out of memory beside another run."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ...shroud import write_shroud
from ...subd import surface_file

ROOT = Path(__file__).resolve().parents[3]
CELL, FINER = 2.0, 4          # mm a cell; the field is read this many times finer


def level_surface(path):
    """The field's surface holding its own volume, closed (void all round it)."""
    import trimesh
    from scipy import ndimage
    from skimage import measure

    x = np.pad(np.load(path)["x"].astype(float), 3)
    solid = x.mean()
    at = np.stack(np.meshgrid(*[np.arange(n * FINER) / FINER for n in x.shape], indexing="ij"))
    x = ndimage.map_coordinates(ndimage.gaussian_filter(x, 0.7), at, order=3, mode="constant")
    v, f, _, _ = measure.marching_cubes(x, np.quantile(x, 1 - solid), spacing=(CELL / FINER,) * 3, gradient_direction="ascent")
    return max(trimesh.Trimesh(v, f).split(), key=lambda m: abs(m.volume))


def build(fields=(), exteriors=()):
    """(name, STEP path) of each; the file is gone when the next is asked for."""
    for source in (*fields, *exteriors):
        source = ROOT / source
        with TemporaryDirectory() as folder:
            if source.suffix == ".json":
                mesh = write_shroud(str(source), folder)["envelopeMesh"]
            else:
                mesh = str(Path(folder) / "part.stl")
                level_surface(source).export(mesh)
            path = str(Path(folder) / "skin.step")
            surface_file(mesh, path)
            yield source.name.split(".")[0], path
            if source.suffix == ".json":
                study = json.loads(source.read_text(encoding="utf-8"))
                study["shroud"]["form"] = "fair"
                fair = Path(folder) / "fair.json"
                fair.write_text(json.dumps(study), encoding="utf-8")
                made = write_shroud(str(fair), str(Path(folder) / "fair"), base_dir=str(source.parent))
                yield source.name.split(".")[0] + "-fair", made["exterior"]["step"]
