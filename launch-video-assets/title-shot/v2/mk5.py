import json,os
def P(name,stl,u,v,depth,size,rot,mat='alu',cards=()): return dict(name=name,stl='src/'+stl,u=u,v=v,depth=depth,size=size,rot=rot,mat=mat,cards=list(cards))
card=lambda n,power,shift=(.25,.3),size=(1.6,1.6),**k: dict(n=n,power=power,shift=list(shift),size=list(size),**k)
import sys
BU,BV,BS,BR,BC,HU,HV,HS,HR=json.loads(sys.argv[1])
S=json.load(open('/tmp/w/t2.json'))
S['parts']=[
 P('hx','hx3t.stl',HU,HV,10,HS,HR,cards=[card([0,-1,0],2.6,(-.32,.42),(1.7,1.7))]),
 P('bracket','bracket5.stl',BU,BV,9.6,BS,BR,cards=BC),
 P('hook','hook.stl',.435,.815,11.6,1.3,[12,8,14],cards=[card([0,-1,0],1.6,(.2,.3),(1.4,1.4))]),
]
if os.path.exists('/tmp/w/src/wrist.stl'): S['parts'].append(P('wrist','wrist.stl',.47,.175,10.2,2.2,[20,80,0]))
json.dump(S,open('/tmp/w/t5.json','w'),indent=1)
