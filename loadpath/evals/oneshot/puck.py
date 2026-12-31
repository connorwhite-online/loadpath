"""Our own handheld sensor puck as a one-render product: `examples/enclosure/sensor_puck.py`, whose exterior, board and USB-C receptacle are
generic drawings by loadpath (no maker's interior to compare with). It is the small, simple case: one port, one board, one cell, one motor.
Needs the repository, since the example is not in the package."""
from __future__ import annotations

import importlib.util
import json
import os
import tempfile


def build():
    import trimesh

    here = os.path.join(os.path.dirname(__file__), *[".."] * 3, "examples", "enclosure", "sensor_puck.py")
    spec = importlib.util.spec_from_file_location("sensor_puck", here)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    with tempfile.TemporaryDirectory() as d:
        with open(example.write(d)) as fh:
            brief = json.load(fh)
        meshes = {k: trimesh.load(os.path.join(d, k + ".stl"), force="mesh") for k in ("exterior", "port", "board", "usbc")}
    shown, port = meshes["usbc"].copy(), meshes["port"].bounds.mean(0)
    move = port - shown.bounds.mean(0)
    move[1] = meshes["exterior"].bounds[0][1] + 0.2 - shown.bounds[0][1]
    shown.apply_translation(move)
    hollow = meshes["exterior"].difference(meshes["port"].copy().apply_translation([0, 4.0, 0]), engine="manifold")      # so the socket's mouth is dark
    brief.pop("resolution")
    brief.update(name="puck", rest="-z")
    product = {"name": "puck-drawn", "exterior": "../exterior.stl", "parts": [{"id": "body", "shape": "body.stl"}],
               "components": [{"id": "usbc", "shape": "usbc.stl"}]}
    return brief, meshes, {"body": hollow, "usbc": shown}, product
