"""Re-read a finished run's best part with this tree's tet cross-check, at the run's own band.
Usage (cwd = the tree to test): python tetscore.py STUDY RUNDIR OUT.json. Reports the peak stress; the recorded safety factor is
re-derived from the peak ratio between trees (the raw cross-check ignores the layer-bond strength the run applies).
with this tree's loadpath. Same mesh, same band as the run."""
import sys, os, json
sys.path.insert(0, os.getcwd())
import loadpath
from loadpath.__main__ import _load, _load_mesh_file
from loadpath.spec import study_from_dict
from loadpath.domain import choose_pitch
from loadpath.crosscheck import crosscheck, settle
st, rd, out = sys.argv[1:4]
raw = _load(st); base = os.path.dirname(os.path.abspath(st))
r = _load(os.path.join(rd, "report.json"))
part = os.path.join(rd, os.path.basename(r["outcomes"][r["best"]]["stl"])) if r.get("outcomes") and r.get("best") is not None and "stl" in r["outcomes"][r["best"]] else os.path.join(rd, "best.stl")
study = study_from_dict(raw, base_dir=base)
import dataclasses
if r.get('orientation'):
    study = dataclasses.replace(study, print_direction=r['orientation'][0]['direction'])
mesh = _load_mesh_file(part)
o = r['deliver'] if False else None
cf = None
for oc in r['outcomes']:
    if oc.get('stl') and os.path.basename(oc['stl']) == os.path.basename(part): cf = oc.get('confirm')
cf = cf or r['outcomes'][r['best']].get('confirm') or {}
band = cf.get('contactBand') or choose_pitch(study)
cc = settle(study, mesh, crosscheck(study, mesh, contact_band=band), contact_band=band)
print('run recorded', cf.get('safetyFactor'), 'band', band)
json.dump({"loadpath": loadpath.__file__, "part": part, "band": band, "dir": study.print_direction, "safetyFactor": cc["safetyFactor"],
           "cases": [{k: c.get(k) for k in ("name", "peakStress", "safetyFactor", "deflection", "uncertain", "bondRange", "bond") } for c in cc["cases"]],
           "keys": sorted(cc.keys())}, open(out, "w"), indent=1, default=str)
print(os.path.basename(rd), cc["safetyFactor"])
