"""The outer envelope: an open shell comes back one closed skin, exact on the source."""
import numpy as np
import trimesh

from loadpath.envelope import envelope_mesh


def test_a_sphere_with_a_window_is_sealed_on_its_own_surface():
    s = trimesh.creation.icosphere(subdivisions=4, radius=30.0)
    c = s.triangles_center
    keep = ~((c[:, 2] > 0) & (np.hypot(c[:, 0], c[:, 1]) < 6.0))        # a round window, 12 mm across, in a sheet
    m, rep = envelope_mesh(s.vertices, s.faces[keep], pitch=1.0)
    assert rep["closed"] and m.is_watertight and m.euler_number == 2
    assert rep["probe"] <= 8.0                                           # the smallest ball on the ladder that cannot enter
    r = np.linalg.norm(m.vertices, axis=1)
    away = np.hypot(m.vertices[:, 0], m.vertices[:, 1]) > 10.0           # off the bridged window
    chord = 30.0 * (1 - np.cos(np.radians(2.0)))                         # the icosphere's own facets
    assert np.abs(r[away] - 30.0).max() < chord + 0.35                   # exact on the sheet to a third of a pitch at worst
    assert np.median(np.abs(r[away] - 30.0)) < chord + 0.02
    assert r.min() > 30.0 * np.cos(np.arcsin(6.0 / 30.0)) - 8.0          # the window bridged, not caved in


def test_a_closed_box_comes_back_as_it_is():
    b = trimesh.creation.box(extents=(40.0, 30.0, 20.0))
    m, rep = envelope_mesh(b.vertices, b.faces, pitch=0.5)
    assert rep["closed"] and rep["probe"] == 0.75
    assert abs(m.volume - b.volume) / b.volume < 0.01


def test_a_panel_with_its_back_face_a_node_behind_is_sealed_on_its_front():
    _check_front_sheet(1.5)   # buried, it must not freeze the front to the grid


def test_a_panel_thinner_than_the_grid_still_follows_its_front():
    _check_front_sheet(0.5)   # a node between the faces can be nearer the back


def _check_front_sheet(thickness):
    s = trimesh.creation.icosphere(subdivisions=4, radius=30.0)
    c = s.triangles_center
    keep = ~((c[:, 2] > 0) & (np.hypot(c[:, 0], c[:, 1]) < 6.0))
    back = s.vertices * ((30.0 - thickness) / 30.0)
    V = np.vstack([s.vertices, back])
    F = np.vstack([s.faces[keep], s.faces[keep][:, ::-1] + len(s.vertices)])
    m, rep = envelope_mesh(V, F, pitch=1.0)
    assert rep["closed"] and m.is_watertight and m.euler_number == 2
    r = np.linalg.norm(m.vertices, axis=1)
    away = np.hypot(m.vertices[:, 0], m.vertices[:, 1]) > 10.0
    chord = 30.0 * (1 - np.cos(np.radians(2.0)))
    assert np.percentile(np.abs(r[away] - 30.0), 90) < chord + 0.05      # on the front sheet, not the transforms' staircase (was 0.35)


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)
