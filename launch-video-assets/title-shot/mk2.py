import json
def P(name,stl,u,v,depth,size,rot,mat='alu',cards=()): return dict(name=name,stl='src/'+stl,u=u,v=v,depth=depth,size=size,rot=rot,mat=mat,cards=list(cards))
card=lambda n,power,shift=(.25,.3),size=(1.6,1.6),**k: dict(n=n,power=power,shift=list(shift),size=list(size),**k)
ARM=[56,-64,10]
S={'cam':dict(lens=70,focus=9.6,fstop=.42),
'mats':{'alu':dict(color=[.62,.63,.65],rough=.24),'dark':dict(color=[.30,.305,.32],rough=.15)},
'parts':[
 P('arm','arm-ex.stl',.832,.50,9.6,2.82,ARM,cards=[card([0,0,1],2.4,(-.25,.3),(1.5,1.5)),card([0,-1,0],.7,(.35,.3),(1.2,1.2),color=[1,.62,.34])]),
 P('hx','hx-cut.stl',.138,.515,10,2.25,[8,-14,28],cards=[card([0,-1,0],2.6,(-.32,.42),(1.7,1.7))]),
 P('absorber','abs.stl',.61,.83,11.2,1.05,[34,14,30],cards=[card([0,0,1],2.6,(.2,.3),(1.4,1.4))]),
 P('duct','duct2.stl',.365,.125,11,1.22,[24,22,172]),
 P('canopy','canopy-finished.stl',.572,.125,12.2,.92,[25,10,-40]),
 P('crank','bell-crank.stl',.375,.825,12.4,1.15,[40,38,-20],cards=[card([0,0,1],1.6,(.4,.38),(1.4,1.4))]),
],
'lights':[
 dict(name='top',pos=[0,14,9],aim=[0,10.5,0],size=[12,3],power=1500,color=[.93,.96,1],fade=[.35,.45]),
 dict(name='left',pos=[-8,8,1.5],aim=[0,10.5,0],size=[1.6,8],power=600,color=[.85,.92,1],fade=[.4,.35]),
 dict(name='right',pos=[8.5,14,-1],aim=[0,11,0],size=[1.2,8],power=900,color=[1,.55,.25],fade=[.4,.35]),
 dict(name='under',pos=[-3,12,-7],aim=[0,11,0],size=[7,1.2],power=350,color=[1,.5,.22],fade=[.4,.4]),
 dict(name='front',pos=[2,-1,5],aim=[0,10.5,0],size=[5,2],power=160,color=[1,.97,.93],fade=[.45,.45])],
'env':[dict(dir=[0,.1,1],outer=70,inner=0,strength=.4,color=[.86,.93,1]),
 dict(dir=[-1,-.5,.25],outer=50,inner=0,strength=.10,color=[.8,.9,1]),
 dict(dir=[1,.1,-.45],outer=32,inner=0,strength=.9,color=[1,.52,.22]),
 dict(dir=[0,-1,.1],outer=170,inner=20,strength=.03,color=[.7,.8,1])],'exposure':.35}
json.dump(S,open('/tmp/w/t2.json','w'),indent=1)
