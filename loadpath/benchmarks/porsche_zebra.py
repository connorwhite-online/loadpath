"""Compare source and STEP reflections on Karol Miklas's 911 Carrera 4S (CC BY-SA 4.0).

With the surface and render extras, first run porsche_vertices, then
python -m loadpath.benchmarks.porsche_zebra porsche.glb out --width 1600

The four fitted supports replace positions and normals at their samples,
keeping the GLB triangles. Interpolation between samples is for display.
The printed grades inspect the trimmed STEP faces, never the joins
or the rest of the car. Both views omit the shadow card and clear coat.
"""
import argparse
from pathlib import Path

import numpy as np
import trimesh

from .. import classa
from ..step import read_step
from .porsche_vertices import panel_meshes


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _replacement(points, path):
    """Recover the fit's principal coordinates, allowing for SVD sign flips."""
    shape = read_step(path)
    face, = classa._topology(shape)[0]
    ev = classa._face_eval(face)
    centred = points - points.mean(0)
    axes = np.linalg.svd(centred, full_matrices=False)[2][:2]
    xy = centred @ axes.T
    uv = (xy - xy.min(0)) / np.ptp(xy, axis=0)
    # STEP can come from another machine with different principal axis signs.
    corners = ev.derivs(np.array([[0., 0.], [1., 0.], [0., 1.]]))[0, 0]
    for i, vector in enumerate(corners[1:] - corners[0]):
        if vector @ axes[i] < 0:
            uv[:, i] = 1 - uv[:, i]
    d = ev.derivs(uv)
    rms = np.sqrt(np.mean(np.sum((points - d[0, 0])**2, axis=1)))
    print(path.name, classa.check(shape, grid=36)["class"], f"{rms:.3f} mm RMS", flush=True)
    return d[0, 0] / 1000, _unit(np.cross(d[1, 0], d[0, 1]))


def _car(scene, out):
    from scipy.spatial import cKDTree

    # Honour node transforms and the GLB's original shading normals.
    vertices, normals, triangles, materials = [], [], [], []
    offset = 0
    for node in scene.graph.nodes_geometry:
        transform, key = scene.graph[node]
        mesh = scene.geometry[key]
        material = mesh.visual.material.name
        if material in ("Material", "coat", "logo"):
            continue
        vertices.append(trimesh.transform_points(mesh.vertices, transform))
        normals.append(_unit(mesh.vertex_normals @ np.linalg.inv(transform[:3, :3])))
        triangles.append(mesh.faces + offset)
        offset += len(mesh.vertices)
        materials.append(np.full(len(mesh.faces), material))
    v, n, f, mat = map(np.concatenate, (vertices, normals, triangles, materials))
    # Keep the neighbouring triangles untouched, including any vertices
    # shared with the rim. Only the selected triangles use STEP samples.
    fitted_faces = f.copy()
    tree = cKDTree(v.astype(np.float32))
    samples = dict(panel_meshes(scene))
    if set(samples) != {"roof", "hood", "windshield", "rear"}:
        raise ValueError("expected the Porsche hood, roof and both windows")
    for name, panel in samples.items():
        points = panel.vertices
        xyz, normal = _replacement(points, out / f"{name}-panel.step")
        # Match seam copies at the float32 precision of exterior._weld.
        matches = tree.query_ball_point((points / 1000).astype(np.float32), 0)
        if not all(matches):
            raise ValueError(f"missing source vertices for {name}")
        lookup = np.full(len(v), -1)
        lookup[np.concatenate(matches)] = np.repeat(np.arange(len(points)), list(map(len, matches)))
        candidates = np.flatnonzero((lookup[f] >= 0).all(1))
        keys = set(map(tuple, np.sort(panel.faces, axis=1)))
        ids = [i for i in candidates if tuple(sorted(lookup[f[i]])) in keys]
        if len(ids) != len(panel.faces):
            raise ValueError(f"could not identify the original triangles for {name}")
        fitted_faces[ids] = lookup[f[ids]] + offset
        vertices.append(xyz)
        # Keep the outward side lit even if STEP parameter axes are reversed.
        if (normal * panel.vertex_normals).sum() < 0:
            normal = -normal
        normals.append(normal)
        offset += len(points)
        mat[ids] = "paint"  # the same striped finish on glass in both views
    return (v, n, f), (np.concatenate(vertices), np.concatenate(normals), fitted_faces), mat


def _studio(ray, n, mat):
    """One set of parallel strip lights shared by every panel and view."""
    q = (ray*n).sum(1, keepdims=True)
    reflected = ray - 2*q*n
    y = reflected[:, 1:2]
    fresnel = (1 - abs(q))**3
    soft = np.maximum(0, n @ _unit(np.array([-.3, .88, .2])))[:, None]
    sky = (np.maximum(y, 0)*[60, 77, 98] + np.exp(-((y-.26)/.085)**2)*[68, 85, 100]
           + np.exp(-((y-.7)/.26)**2)*[34, 37, 40] + fresnel*[49, 61, 77])
    angle = np.arcsin(np.clip(reflected @ _unit(np.array([.24, .85, .45])), -1, 1))
    light = (.5 + .5*np.tanh((np.cos(32*angle + .4)-.18)*5))[:, None]
    colors = [12, 15, 19] + soft*[19, 21, 23] + sky*.25
    colors[mat == "paint"] = ([11, 21, 29] + soft*[5, 22, 34] + sky*.24
                              + light*([126, 168, 178] + soft*[68, 30, 10] + fresnel*40))[mat == "paint"]
    metal = (mat == "silver") | (mat == "lights")
    colors[metal] = [38, 42, 50] + soft[metal]*60 + sky[metal]*1.33
    glass = mat == "glass"
    colors[glass] = [22, 28, 35] + sky[glass]*.85 + 145*np.exp(-((abs(q[glass])-.865)/.034)**2)
    window = mat == "window"
    colors[window] = [6, 13, 21] + sky[window]*.4 + 36*(reflected[window, 2:3]+1)**2
    colors[mat == "Material.001"] = [231, 105, 9]
    return colors


def _render(mesh, materials, source, direction, width):
    from embreex import mesh_construction, rtcore_scene
    from PIL import Image

    vertices, normals, faces = mesh
    scene = rtcore_scene.EmbreeScene()
    mesh_construction.TriangleMesh(scene, vertices.astype("f"), faces.astype("i"))
    # Frame both views on the *source* bounds so the camera never moves.
    centre = (source.max(0) + source.min(0))/2
    span = np.ptp(source, axis=0)
    back = _unit(np.array(direction))
    right = _unit(np.cross([0, 1, 0], back))
    up = np.cross(back, right)
    eye = centre + 2.3*span.max()*back
    xy = (source-eye) @ np.stack([right, up]).T / ((eye-source) @ back)[:, None]
    scale = max(np.ptp(xy, axis=0) / [.9, .41])
    ox, oy = (xy.min(0) + xy.max(0))/2
    height = round(width*9/16)
    pixels = np.empty((height*width, 3), np.uint8)
    for start in range(0, len(pixels), 100000):
        ix = np.arange(start, min(start + 100000, len(pixels)))
        u, v = (ix % width + .5)/width - .5, (ix//width + .5 - height/2)/width
        ray = _unit(-back + (ox+scale*u[:, None])*right + (oy+scale*(.025-v[:, None]))*up)
        hits = scene.run(np.broadcast_to(eye, ray.shape).astype("f"), ray.astype("f"), output=1)
        floor = eye + ray*((-span[1]/2 + centre[1] - eye[1])/ray[:, 1:2])
        x, _, z = ((floor-centre)/span).T
        shadow = np.exp(-(x/.53)**6 - (z/.51)**8)
        rgb = [7, 10, 16] + np.exp(-3*u[:, None]**2-30*(v[:, None]-.055)**2)*[39, 48, 57]
        rgb *= 1 - .97*shadow[:, None]
        hit = hits["primID"] >= 0
        if hit.any():
            p = hits["primID"][hit]
            a, b = hits["u"][hit, None], hits["v"][hit, None]
            i, j, k = faces[p].T
            n = _unit(normals[i]*(1-a-b) + normals[j]*a + normals[k]*b)
            rgb[hit] = _studio(ray[hit], n, materials[p])
        pixels[ix] = np.clip(rgb, 0, 255)
    return Image.fromarray(pixels.reshape(height, width, 3))


def main():
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("out", type=Path, help="output directory from porsche_vertices")
    parser.add_argument("--width", type=int, default=1600)
    args = parser.parse_args()
    source, fair, materials = _car(trimesh.load_scene(args.model, process=False), args.out)
    width = args.width
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans Mono"), round(.013*width))
    title = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), round(.024*width))
    for view, direction in [("front", [-.89, .57, .83]), ("rear", [.72, .66, -.92])]:
        pair = Image.new("RGB", (width, 2*round(width*9/16)))
        for index, mesh in enumerate([source, fair]):
            pic = _render(mesh, materials, source[0], direction, 2*width)
            pic = pic.resize((width, pair.height//2), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(pic)
            label = "FAIRED HOOD, ROOF + FRONT AND REAR GLASS   /   REST ORIGINAL" if index else "SOURCE MESH"
            draw.text((width*.05, width*.04), "911 Carrera 4S", font=title, fill="#e6f0f5", anchor="lm")
            draw.text((width*.95, width*.04), label, font=font, fill="#a0d8e2", anchor="rm")
            if index:
                draw.text((width*.95, pic.height-width*.022), "MODEL BY KAROL MIKLAS   /   CC BY-SA 4.0",
                          font=font, fill="#90a5b6", anchor="rm")
            pair.paste(pic, (0, index*pic.height))
        pair.save(args.out / f"{view}-pair.png")


if __name__ == "__main__":
    main()
