"""Runs the independent solver over the shelf-bracket results of both arms, one
requirement change at a time, and collects its safety factors."""
import json, subprocess, sys
import os
R=os.environ.get("SURVIVE_RUNS","runs")
PLA=dict(E=2300,nu=0.36,strength=51); AL=dict(E=68900,nu=0.33,strength=276)
base=dict(fac=0.015,screws=[[20,0,2.25],[100,0,2.25]],bore_len=8.5,load_box=[[0,115,-8],[150,120,8]],force=[0,-78.48,0],**PLA)
spec={"baseline":base,
 "load-x2":{**base,"force":[0,-156.96,0]},
 "move-screw":{**base,"screws":[[20,0,2.25],[85,0,2.25]]},
 "milled-6061":{**base,**AL},
 "m6-screws":{**base,"screws":[[20,0,3.25],[100,0,3.25]]},
 "deeper-shelf":{**base,"load_box":[[0,115,-8],[220,120,8]]}}
out={}
for arm in ("loadpath","cad"):
    for ch,s in spec.items():
        stl=f"{R}/{arm}/shelf-bracket-pla/{ch}/part.stl"
        p=subprocess.run(["/opt/cadenv/bin/python","indep.py",stl,json.dumps(s)],capture_output=True,text=True)
        try: r=json.loads(p.stdout.strip().splitlines()[-1])
        except Exception: r={"error":p.stderr[-300:]}
        out[f"{arm}/{ch}"]=r; print(arm,ch,{k:(round(v,2) if isinstance(v,float) else v) for k,v in r.items() if k in("SF_far","SF_p995","tets","error")},flush=True)
json.dump(out,open(f"{R}/shelf-independent-fine.json","w"),indent=1)
