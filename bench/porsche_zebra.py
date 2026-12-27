"""Inspect reopened Carrera STEP faces in identical, adjustable strip lights.

After bench/porsche_highlight.py --output out/nets.npz --step-dir out/step,
run python bench/porsche_zebra.py out. Assumes its axis-aligned charts.
Add --inspect out/audit to the benchmark to include diagonal lights.
Checked on the reopened faces against the benchmark's cell-centre rays.
The viewer stores signed 16-bit screen-space reflected directions. The
reported metrics come from the unquantized original STEP checks.
Checked deferred redraws against full repaints using projected rays
from the pinned GLB, including scrolling, resets and printing.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

from loadpath import stepedit


PANELS = {"hood": "Hood", "roof": "Roof", "door-X": "Door −X", "door+X": "Door +X",
          "windshield": "Windshield", "rear_glass": "Rear glass"}
MODES = {"fairfit": "Fairfit", "highlight": "Two directions", "highlight4": "Four directions",
         "isotropic": "All directions"}


def rays(surface, axis, u, v):
    # Viewed down the depth axis. Project 2(n·eye)n − eye into the screen.
    n = np.cross(surface.derivative(u, v, 1, 0), surface.derivative(u, v, 0, 1))
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return 2 * n[..., axis:axis+1] * n[..., [1-axis, 2]]


def viewer(root):
    stats = json.loads((root / "nets.json").read_text())
    modes = {k: v for k, v in MODES.items() if k != "highlight4" or "hood_highlight4" in stats}
    steps = root / "step" if (root / "step").is_dir() else root
    rows = []
    for name, label in PANELS.items():
        axis = 0 if name.startswith("door") else 1
        ref = stats[name + "_fairfit"]["rotatedMean"]
        cells = []
        for key, title in modes.items():
            stem = name + "_" + key
            r = stats[stem]
            if not r["stepReadback"]:
                raise ValueError("rerun the benchmark with --step-dir")
            face, = stepedit.Model.read(str(steps / (stem + ".step"))).faces
            surface, error = stepedit.to_surface(face, nurbs=True)
            if error:
                raise ValueError(error)
            span = np.ptp(surface.poles, axis=(0, 1))[[1-axis, 2]]
            shape = np.rint(448 * span/span.max()).astype(int)
            pixels = rays(surface, axis, *[(np.arange(n) + .5)/n for n in shape])
            # Doors have a vertical first coordinate. Keep the physical aspect.
            screen = pixels if axis == 0 else pixels.swapaxes(0, 1)
            data = base64.b64encode(np.rint(32767*screen[::-1]).astype("<i2").tobytes()).decode()
            score = 100 * (r["rotatedMean"]/ref - 1)
            delta = f"{score:+.1f}%" if key != "fairfit" else "baseline"
            cells.append(f'<figure><b>{title}</b><span>{delta}</span>'
                         f'<canvas width="{screen.shape[1]}" height="{screen.shape[0]}" data-ray="{data}"></canvas>'
                         f'<figcaption>{r["testRms"]:.3f} mm RMS · {r["outsideBand"]} outside · '
                         f'{r["medianMs"]:.0f} ms</figcaption></figure>')
        rows.append(f'<section><h2>{label}</h2>{"".join(cells)}</section>')
    page = PAGE.replace("NMODES", str(len(modes)))
    (root / "zebra.html").write_text(page.replace("<!--panels-->", "".join(rows)), encoding="utf-8")


PAGE = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Carrera 4S · Reflection study</title>
<style>
*{box-sizing:border-box}body{background:#0c151f;color:#e9f4fa;font:16px/1.5 system-ui;margin:auto;
 max-width:1420px;padding:3vw}header{color:#87dfca;letter-spacing:.16em;font-size:.8rem}
h1{font-size:clamp(1.6rem,4vw,3.6rem);letter-spacing:-.04em;margin:.35em 0}
p,footer,figcaption{color:#acc1cd}p{max-width:83ch}nav{display:flex;flex-wrap:wrap;gap:1em;
 position:sticky;top:0;padding:16px 0;background:#0c151ff7;align-items:center;z-index:1}
input{accent-color:#87dfca;max-width:30vw;vertical-align:middle}button{border:1px solid #53877e;
 border-radius:6px;color:#87dfca;background:none;padding:8px 18px;cursor:pointer}
section{display:grid;grid-template-columns:repeat(NMODES,1fr);gap:1.4vw;border-top:1px solid #364753;
 padding:1.2em 0 2em}h2{grid-column:1/-1;margin:0;font-size:1.25em}
figure{margin:0;min-width:0}canvas{display:block;width:100%;margin:.7em 0}span,a{color:#87dfca}
span{float:right}figcaption,figure,footer{font:14px/1.6 system-ui;font-variant-numeric:tabular-nums}
@media(max-width:950px){section{grid-template-columns:repeat(2,1fr)}}
@media(max-width:600px){section{grid-template-columns:1fr;gap:1.2em}nav{gap:.5em;font-size:13px}}
</style>
<header>LOADPATH &nbsp; / &nbsp; PORSCHE 911 CARRERA 4S</header>
<h1>Reflection lines across six windows</h1>
<p>Move the lights to compare the same view on NMODES reopened STEP faces per window.
Percentages show the change in mean reflection variation over 180 angles. Lower is smoother.
Each face has 1,024 test points. The count outside uses the 0.5 mm soft band.
Times are warm medians for fitting only.</p>
<nav><label>Angle <input id="angle" type="range" min="0" max="180" step=".5" value="32"></label>
<label>Cycles <input id="cycles" type="range" min="3" max="36" value="14"></label>
<label>Phase <input id="phase" type="range" min="0" max="360" value="0"></label>
<button id="reset">Reset lights</button></nav>
<!--panels-->
<footer>Adapted from the <a href="https://github.com/playcanvas/web-components/blob/3bbc62b84a657016813082075b1a0d5afb5d996b/examples/assets/models/porsche-911-carrera-4s.glb">Porsche 911 Carrera 4S</a>
by Karol Miklas via PlayCanvas. Fit, reflection and render study under
<a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>.</footer>
<script>
const views = Array.from(document.querySelectorAll('canvas'), canvas => {
  const ctx = canvas.getContext('2d'), image = ctx.createImageData(canvas.width,canvas.height);
  const bytes = Uint8Array.fromBase64 ? Uint8Array.fromBase64(canvas.dataset.ray)
    : Uint8Array.from(atob(canvas.dataset.ray), c => c.charCodeAt(0));
  const data = new DataView(bytes.buffer), ray = new Float32Array(bytes.length/2);
  for (let i=0; i<ray.length; i++) ray[i] = data.getInt16(2*i,true)/32767;
  const rgba = image.data;
  const packed = new Uint32Array(rgba.buffer, rgba.byteOffset, rgba.length/4);
  return {canvas,ctx,image,ray,packed,visible:true};
});
const controls = Array.from(document.querySelectorAll('input'));
// Use the same byte order for the palette and ImageData on every platform.
const [dark, light] = new Uint32Array(new Uint8ClampedArray([26,44,61,255, 230,244,250,255]).buffer);

function paint(all=false){
  const [angle,cycles,phase] = controls.map(c => Number(c.value));
  const a = angle*Math.PI/180, x = Math.cos(a)*cycles*2*Math.PI, y = Math.sin(a)*cycles*2*Math.PI;
  const offset = phase*Math.PI/180;
  const key = [angle,cycles,phase].join('/');
  for (const view of views){
    if ((!all && !view.visible) || view.drawn === key) continue;
    const {ctx,image,ray,packed} = view;
    const p = image.data;
    // .5 + 3*cos saturates at ±1/6. Only the transition needs
    // channel-by-channel clamped rounding.
    for(let i=0,j=0;i<ray.length;i+=2,j++){
      const c = Math.cos(x*ray[i]+y*ray[i+1]+offset);
      if (c >= 1/6) packed[j] = light;
      else if (c <= -1/6) packed[j] = dark;
      else {
        const f = .5+3*c;
        p[4*j]=26+204*f; p[4*j+1]=44+200*f; p[4*j+2]=61+189*f; p[4*j+3]=255;
      }
    }
    ctx.putImageData(image,0,0);
    view.drawn = key;
  }
}
// Sample the latest settings once per display frame, including resets
// made while a drag is still queued.
let pending = false;
function schedule(){
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {pending = false; paint()});
}
for(const c of controls) c.addEventListener('input',schedule);
document.getElementById('reset').onclick = () => {
  for(const c of controls) c.value = c.defaultValue;
  schedule();
};
// Start with a complete sheet. While dragging, leave hidden canvases
// alone and catch them up with the latest settings when they reappear.
paint();
if (typeof IntersectionObserver !== 'undefined'){
  const byCanvas = new Map(views.map(view => [view.canvas,view]));
  const observer = new IntersectionObserver(entries => {
    for (const {target,isIntersecting} of entries){
      const view = byCanvas.get(target);
      if (isIntersecting && !view.visible) schedule();
      view.visible = isIntersecting;
    }
  });
  for (const view of views) observer.observe(view.canvas);
}
if (typeof window !== 'undefined') window.addEventListener('beforeprint', () => paint(true));
</script></html>
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    viewer(parser.parse_args().directory)
