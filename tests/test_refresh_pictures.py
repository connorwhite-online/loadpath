# ci-group: analysis
"""Every tracked picture under docs/images is owned by a job in tools/refresh_pictures.py, so a new picture
cannot be added without saying what remakes it (and the whole refresh can be re-run after each measurable step)."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("refresh_pictures", ROOT / "tools" / "refresh_pictures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_picture_has_an_owner():
    mod = _load()
    unowned = [p for p in mod.tracked_images() if not mod.owner(p)]
    assert not unowned, f"add a job (or extend an outputs glob) in tools/refresh_pictures.py for: {unowned}"


def test_jobs_are_well_formed():
    mod = _load()
    ids = [j["id"] for j in mod.JOBS]
    assert len(ids) == len(set(ids))
    for j in mod.JOBS:
        assert j["cmd"] or j["note"], f"{j['id']}: a job with no command must say who makes the picture"
