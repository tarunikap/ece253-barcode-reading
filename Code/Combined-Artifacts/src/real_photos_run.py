import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import sys, cv2, numpy as np, itertools, json

import combined_methods as C, nafnet_local as N
from real_photos_cfg import DISP, TRUTH
ALL=[('No processing',''),('Low light only (Retinex+NLM)','EN'),('Curvature only (unwarp)','U'),('Motion blur only (NAFNet)','D'),
     ('Retinex first','ENADU'),('Best pipeline','GADUEN')]
def steps(g,o):
    for s in o:
        if s=='G': g=C.gain(g)
        elif s=='A': g=C.bar_average(g)
        elif s=='D': g=N.nafnet(g)
        elif s=='U': g,_=C.unwarp(g)
        elif s=='E': g=C.enhance(g)
        elif s=='N': g=C.nlm(g)
    return g
def box(i,img):
    x0,x1,y0,y1,W,H=DISP[i]; sx,sy=img.shape[1]/W,img.shape[0]/H
    return int(y0*sy),int(y1*sy),int(x0*sx),int(x1*sx)
def variants(img,b):
    y0,y1,x0,x1=b; H,W=y1-y0,x1-x0; h,w=img.shape
    for dy,dx in itertools.product([0,0.08],[0.08,0.15,0.25]):
        v=img[max(0,int(y0-dy*H)):min(h,int(y1+dy*H)), max(0,int(x0-dx*W)):min(w,int(x1+dx*W))]
        s=700/v.shape[1]; yield cv2.resize(v,None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
if __name__=='__main__':
    pipes=[p for p in ALL if p[1] in sys.argv[1].split(',')] if len(sys.argv)>1 else ALL
    out={}
    for i in DISP:
        img=cv2.imread(ROOT + f'/data/real_combined/o{i}.jpg',0).astype(np.float32)/255; vs=list(variants(img,box(i,img)))
        for name,o in pipes:
            reads=set()
            for v in vs: reads|=C.dec_any(steps(v.copy(),o))
            t=TRUTH[i]; ok=bool(t) and any(t in r for r in reads); wrong=sum(1 for r in reads if t and t not in r)
            out.setdefault(name,{})[i]=dict(reads=sorted(reads),ok=ok,wrong=wrong); print(i,name,sorted(reads),'OK' if ok else '',flush=True)
    json.dump(out,open(ROOT + '/results/' + (sys.argv[2] if len(sys.argv)>2 else 'res.json'),'w'),indent=1)
