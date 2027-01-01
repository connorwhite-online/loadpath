"""Type over the title still: title_overlay.py raw.png out.png (headless Chromium; sizes scale with the frame)."""
import sys, os, base64, asyncio, glob
from PIL import Image
raw, out = map(os.path.abspath, sys.argv[1:3]); T = os.environ.get('TITLE_FONTS', os.path.dirname(os.path.abspath(__file__)) + '/fonts/')
svg = open('/mnt/project-files/robot-arm-fileset/drawings/loadpath-lettering.svg').read().replace('width="580" height="99"', 'style="width:31vw;display:block"').replace('#000000', '#f4f5f7')
# feathered blur behind the type: three backdrop blurs, each stronger and tighter, so sharpness falls off with no edge
blur = ''.join(f'<i style="backdrop-filter:blur({b}vw);mask-image:radial-gradient(closest-side,#000 {a}%,transparent)"></i>' for b, a in ((.35, 62), (.9, 42), (1.8, 22))) if '--sharp' not in sys.argv else ''
W, H = Image.open(raw).size
html = f'''<style>@font-face{{font-family:I;src:url(file://{T}Inter-Regular.woff2)}}@font-face{{font-family:M;src:url(file://{T}JetBrainsMono-Regular.woff2)}}
*{{margin:0}}body{{width:100vw;height:100vh;background:#000 url(file://{raw}) 0 0/100% 100%;color:#eef0f3;overflow:hidden}}
i{{position:absolute;left:50%;top:50%;width:56vw;height:28vw;transform:translate(-50%,-50%);background:rgba(0,0,0,.07)}}div.c{{position:absolute;left:50%;top:50.2%;transform:translate(-50%,-50%);display:flex;flex-direction:column;align-items:center}}
p{{font:400 2.05vw I,Inter,sans-serif;letter-spacing:-.01em;margin-top:2.5vw;white-space:nowrap}}code{{font:400 1.3vw M,'DejaVu Sans Mono',monospace;color:#c9ced6;margin-top:1.9vw}}b{{color:#f0a35e;font-weight:400;margin-right:.9vw}}</style>
{blur}<div class=c>{svg}<p>Generative design for agents</p><code><b>&#10095;</b>pip install loadpath</code></div>'''
open('/tmp/w/_o.html', 'w').write(html)
js = f"""const{{chromium}}=require('playwright');(async()=>{{const b=await chromium.launch();const p=await b.newPage({{viewport:{{width:{W},height:{H}}}}});await p.goto('file:///tmp/w/_o.html');await p.evaluate(()=>document.fonts.ready);await p.screenshot({{path:'{out}'}});await b.close()}})()"""
open('/tmp/w/_o.js', 'w').write(js); os.system('NODE_PATH=$(npm root -g) node /tmp/w/_o.js')
