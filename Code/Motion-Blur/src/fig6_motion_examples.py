import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import sys, pickle, cv2, numpy as np, pandas as pd

import nafnet_local as N, real_pipeline as R
from pyzbar.pyzbar import decode
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
res=pd.read_csv(ROOT + '/results/nafnet_finetune_results.csv').set_index('file')
lab=pd.read_csv(ROOT + '/data/nafnet_crops/labels.csv').set_index('file')
prof=pickle.load(open(ROOT + '/results/profiles.pkl','rb'))
rows=[('IMG_2592_pos1.png','1/100 s'),('IMG_2584_pos2.png','1/50 s'),('IMG_2587_pos2.png','1/25 s'),('IMG_2587_pos3.png','1/25 s')]
def ok(u8,true):
    out={r.data.decode() for r in decode(u8)}|{r.data.decode() for r in decode(cv2.threshold(u8,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)[1])}
    return any(o.lstrip('0')==str(true).lstrip('0') for o in out)
fig,ax=plt.subplots(len(rows),3,figsize=(3.45,2.9),dpi=400)
for i,(f,s) in enumerate(rows):
    g=cv2.imread(ROOT + '/data/nafnet_crops/real/'+f,0).astype(np.float32)/255
    im,pos=lab.loc[f,'image'],int(lab.loc[f,'position']); true=lab.loc[f,'true_string']
    _,w=prof[(im,pos)]
    wi=np.clip(cv2.resize(np.tile(w,(g.shape[0],1)),(g.shape[1],g.shape[0]),interpolation=cv2.INTER_CUBIC),0,1)
    n=N.nafnet(g)
    flags=[bool(res.loc[f,'no_processing']),bool(res.loc[f,'wiener_ew']),bool(res.loc[f,'nafnet_finetuned'])]
    chk=[ok((g*255).astype(np.uint8),true),None,ok((n*255).astype(np.uint8),true)]
    print(f,flags,chk)
    for j,(img,t) in enumerate(zip([g,wi,n],['Input','Wiener + $E_w$','Fine-tuned NAFNet'])):
        a=ax[i,j]; a.imshow(img,cmap='gray',vmin=0,vmax=1,aspect='auto'); a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values(): sp.set_edgecolor('#1a7f4e' if flags[j] else '#c0392b'); sp.set_linewidth(1.1)
        a.set_title(('decodes' if flags[j] else 'fails'),fontsize=6.5,color=('#1a7f4e' if flags[j] else '#c0392b'),pad=2)
        if i==0: a.text(0.5,1.5,t,transform=a.transAxes,ha='center',fontsize=7.5,fontweight='bold')
        if j==0: a.set_ylabel(s,fontsize=7,rotation=0,ha='right',va='center',labelpad=6)
plt.subplots_adjust(left=0.12,right=0.995,top=0.89,bottom=0.01,wspace=0.05,hspace=0.5)
plt.savefig(ROOT + '/figures/fig6_motion_examples.png'); plt.savefig(ROOT + '/figures/fig6_motion_examples.pdf')
