import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import sys, csv, cv2, numpy as np

import combined_methods as C, nafnet_local as N
from PIL import Image, ImageDraw, ImageFont
f='medium_code01_combined.png'
true=[r for r in csv.DictReader(open(ROOT + '/data/combined_synth/labels.csv')) if r['file']==f][0]['true_string']
g0=C.crop_label_rows(cv2.imread(ROOT + '/data/combined_synth/'+f,0).astype(np.float32)/255)
steps=[('Input (curved, blurred, dark)',g0)]
g=C.gain(g0); steps.append(('1  Linear gain',g))
g=C.bar_average(g); steps.append(('2  Average along bars',g))
g=N.nafnet(g); steps.append(('3  NAFNet deblur  (motion blur)',g))
g,th=C.unwarp(g); steps.append(('4  Inverse cylinder unwarp  (curvature)',g))
g=C.nlm(C.enhance(g)); steps.append(('5  Retinex + NLM  (low light)',g))
W,H=620,58; font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',17)
out=Image.new('L',(W,len(steps)*(H+30)),255); d=ImageDraw.Draw(out); y=0
for t,im in steps:
    ok=true in C.dec_any(im)
    d.text((4,y+4),t+('   -> decodes' if ok else '   -> fails'),font=font,fill=0)
    a=np.clip(im,0,1); a=cv2.resize((a*255).astype(np.uint8),(W,H),interpolation=cv2.INTER_AREA)
    out.paste(Image.fromarray(a),(0,y+28)); y+=H+30
    print(t,ok)
out.save(ROOT + '/figures/combined_steps_retinex.png')
