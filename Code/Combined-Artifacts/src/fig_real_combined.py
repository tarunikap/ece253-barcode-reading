import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import sys, cv2, numpy as np

import combined_methods as C
from real_photos_run import variants, steps, box
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sel=[10,8,7]
fig,ax=plt.subplots(len(sel),2,figsize=(3.45,2.9),dpi=400)
for k,i in enumerate(sel):
    img=cv2.imread(ROOT + f'/data/real_combined/o{i}.jpg',0).astype(np.float32)/255
    pick=None
    for v in variants(img,box(i,img)):
        o=steps(v.copy(),'GADUEN'); r=C.dec_any(o)
        if pick is None or r: pick=(v,o,r)
        if r: break
    v,o,r=pick; print(i,r,flush=True)
    ax[k,0].imshow(np.clip(v/np.percentile(v,99.5),0,1),cmap='gray',aspect='auto')
    ax[k,1].imshow(np.clip(o,0,1),cmap='gray',vmin=0,vmax=1,aspect='auto')
    ok=bool(r); lab=('decodes '+sorted(r)[0][-12:]) if ok else 'fails'
    ax[k,0].set_title('input: fails (contrast stretched for display)',fontsize=5.5,color='#c0392b',pad=1.5)
    ax[k,1].set_title('combined pipeline: '+lab,fontsize=5.5,color='#1a7f4e' if ok else '#c0392b',pad=1.5)
    ax[k,0].set_ylabel(f'Photo {i}',fontsize=6.5)
    for a in ax[k]: a.set_xticks([]); a.set_yticks([])
plt.subplots_adjust(left=0.07,right=0.995,top=0.95,bottom=0.01,wspace=0.04,hspace=0.3)
plt.savefig(ROOT + '/figures/fig_real_combined.pdf'); plt.savefig(ROOT + '/figures/fig_real_combined.png')
