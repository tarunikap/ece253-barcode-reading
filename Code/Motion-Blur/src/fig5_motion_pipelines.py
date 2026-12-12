import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig=plt.figure(figsize=(3.45,3.55),dpi=300); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,103); ax.axis('off')
def box(x,y,w,h,title,sub,fc,ec,dash=False):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0,rounding_size=2",fc=fc,ec=ec,lw=0.9,ls='--' if dash else '-'))
    ax.text(x+w/2,y+h-3.2,title,ha='center',va='top',fontsize=6.6,fontweight='bold')
    if sub: ax.text(x+w/2,y+h-9.3,sub,ha='center',va='top',fontsize=5.4,linespacing=1.25)
def arr(x0,y0,x1,y1): ax.annotate('',(x1,y1),(x0,y0),arrowprops=dict(arrowstyle='-|>',lw=0.8,color='#333',mutation_scale=7))
G,GE='#eeeeee','#777777'; B,BE='#dde8fb','#2a6fd6'; N,NE='#dff3ea','#1a8a5a'
box(2,91,96,10,'Blurred barcode crop (located on the printed sheet; fixed)','',G,GE,True)
ax.text(27,83.4,'M1: Wiener + $E_w$ (classical)',ha='center',fontsize=6.3,color=BE,fontweight='bold')
ax.text(73,83.4,'M2: NAFNet (ML)',ha='center',fontsize=6.3,color=NE,fontweight='bold')
box(2,60,46,19,'Average along bars','tilt search ±4°; 1D profile;\nresample to 4 px/module',B,BE)
box(2,36,46,20,'Wiener grid','$\\hat F=H^*G/(|H|^2+K)$\nL = 1–40 px, K ∈ {1e-3…3e-2}',B,BE)
box(2,15,46,17,'Keep lowest $E_w$','bar widths closest to\ninteger modules (blind)',B,BE)
box(52,15,46,64,'Fine-tuned NAFNet','',N,NE)
ax.text(75,47,'U-Net encoder–decoder,\nSimpleGate, global residual\n\nGoPro weights, fine-tuned\n2k steps (L1) on 8k synthetic\nblurred/sharp EAN-13 pairs\n\nno PSF estimate;\ntest codes never seen',ha='center',va='center',fontsize=5.4,linespacing=1.3)
box(2,0.5,96,12,'pyzbar decode','',G,GE)
ax.text(50,3.6,'EAN-13 check digit must be valid',ha='center',fontsize=5.4)
arr(10,90,10,79); arr(90,90,90,79)
arr(25,60,25,56); arr(25,36,25,32)
arr(25,15,25,12.5); arr(75,15,75,12.5)
plt.savefig(ROOT + '/figures/fig5_motion_pipelines.png'); plt.savefig(ROOT + '/figures/fig5_motion_pipelines.pdf')
