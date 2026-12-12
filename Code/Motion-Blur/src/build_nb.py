import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import json

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Zero-shot NAFNet on barcode motion blur (ECE 253, M2 baseline)

Runs the **pretrained NAFNet-GoPro-width64** (no fine-tuning) on the same crops used for the Wiener + Ew results:
35 real hand-held crops (7 photos × 5 codes) and 20 synthetic images (blur 1–4 modules), then decodes with pyzbar.

**You need two files:**
1. `nafnet_inputs.zip` (crops + `labels.csv`, from Claude)
2. `NAFNet-GoPro-width64.pth`: from the official repo README (github.com/megvii-research/NAFNet → *Results and Pre-trained Models* → NAFNet-GoPro-width64 → gdrive)

Runtime → Change runtime type → **T4 GPU** (CPU also works, just slower).
""")

code("""
!apt-get -qq install -y libzbar0 > /dev/null
!pip -q install pyzbar
import os, csv, zipfile, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from pyzbar.pyzbar import decode
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device)
""")

md("""
## 1. Get the inputs and weights
Choose **one** option in the cell below: upload the files directly, or point to them in your Google Drive.
""")

code("""
USE_DRIVE = False                     # True: read both files from Google Drive
DRIVE_DIR = '/content/drive/MyDrive/ece253'   # folder holding nafnet_inputs.zip and the .pth
WEIGHTS = 'NAFNet-GoPro-width64.pth'

if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    zip_path, w_path = f'{DRIVE_DIR}/nafnet_inputs.zip', f'{DRIVE_DIR}/{WEIGHTS}'
else:
    from google.colab import files
    print('Upload nafnet_inputs.zip and NAFNet-GoPro-width64.pth')
    up = files.upload()
    zip_path, w_path = 'nafnet_inputs.zip', WEIGHTS

with zipfile.ZipFile(zip_path) as z: z.extractall('inputs')
labels = list(csv.DictReader(open('inputs/labels.csv')))
print(len(labels), 'crops;', os.path.getsize(w_path) / 1e6, 'MB weights')
""")

md("""
## 2. NAFNet architecture
Defined here (same layer names as the official `NAFNet_arch.py`) so we don't need to install the repo.
`strict=True` loading below confirms that every weight matches.
""")

code("""
class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(c)); self.bias = nn.Parameter(torch.zeros(c)); self.eps = eps
    def forward(self, x):
        mu = x.mean(1, keepdim=True); var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / torch.sqrt(var + self.eps)
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)

class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1); return a * b

class NAFBlock(nn.Module):
    def __init__(self, c, DW_Expand=2, FFN_Expand=2):
        super().__init__()
        dw = c * DW_Expand
        self.conv1 = nn.Conv2d(c, dw, 1)
        self.conv2 = nn.Conv2d(dw, dw, 3, padding=1, groups=dw)
        self.conv3 = nn.Conv2d(dw // 2, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(dw // 2, dw // 2, 1))
        self.sg = SimpleGate()
        ffn = FFN_Expand * c
        self.conv4 = nn.Conv2d(c, ffn, 1)
        self.conv5 = nn.Conv2d(ffn // 2, c, 1)
        self.norm1 = LayerNorm2d(c); self.norm2 = LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros((1, c, 1, 1))); self.gamma = nn.Parameter(torch.zeros((1, c, 1, 1)))
    def forward(self, inp):
        x = self.conv2(self.conv1(self.norm1(inp)))
        x = self.sg(x); x = x * self.sca(x); x = self.conv3(x)
        y = inp + x * self.beta
        x = self.conv5(self.sg(self.conv4(self.norm2(y))))
        return y + x * self.gamma

class NAFNet(nn.Module):
    def __init__(self, img_channel=3, width=64, middle_blk_num=1, enc_blk_nums=(1, 1, 1, 28), dec_blk_nums=(1, 1, 1, 1)):
        super().__init__()
        self.intro = nn.Conv2d(img_channel, width, 3, padding=1)
        self.ending = nn.Conv2d(width, img_channel, 3, padding=1)
        self.encoders, self.decoders, self.ups, self.downs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        chan = width
        for n in enc_blk_nums:
            self.encoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(n)]))
            self.downs.append(nn.Conv2d(chan, 2 * chan, 2, 2)); chan *= 2
        self.middle_blks = nn.Sequential(*[NAFBlock(chan) for _ in range(middle_blk_num)])
        for n in dec_blk_nums:
            self.ups.append(nn.Sequential(nn.Conv2d(chan, chan * 2, 1, bias=False), nn.PixelShuffle(2))); chan //= 2
            self.decoders.append(nn.Sequential(*[NAFBlock(chan) for _ in range(n)]))
        self.padder_size = 2 ** len(self.encoders)
    def forward(self, inp):
        B, C, H, W = inp.shape
        ph = (self.padder_size - H % self.padder_size) % self.padder_size
        pw = (self.padder_size - W % self.padder_size) % self.padder_size
        inp = F.pad(inp, (0, pw, 0, ph))
        x = self.intro(inp); skips = []
        for enc, down in zip(self.encoders, self.downs):
            x = enc(x); skips.append(x); x = down(x)
        x = self.middle_blks(x)
        for dec, up, skip in zip(self.decoders, self.ups, skips[::-1]):
            x = dec(up(x) + skip)
        x = self.ending(x) + inp
        return x[:, :, :H, :W]

net = NAFNet().to(device).eval()
sd = torch.load(w_path, map_location='cpu')
sd = sd.get('params', sd)
net.load_state_dict(sd, strict=True)
print('loaded', sum(p.numel() for p in net.parameters()) / 1e6, 'M params')
""")

md("""
## 3. Run NAFNet and decode
For each crop we try the image as-is and upsampled 2× (real crops are only ~3 px per module).
Two ways of decoding the NAFNet output:
- **NAFNet 2D**: pyzbar on the restored image directly
- **NAFNet + bar averaging**: average the output along the bars into a 1D profile first (the same step the Wiener pipeline uses), for a fair comparison

A code counts as decoded only if pyzbar returns the **correct** string; wrong strings are counted separately.
""")

code("""
def dec_set(u8):
    out = set()
    for im in (u8, cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]):
        for r in decode(im): out.add(r.data.decode())
    return out

def profile_img(g):                          # g: float gray, bars vertical
    h = g.shape[0]; p = g[h // 5: -h // 5 or None].mean(0)
    p = (p - p.min()) / (p.max() - p.min() + 1e-9)
    q = cv2.resize(np.tile(p, (80, 1)), None, fx=3, fy=1, interpolation=cv2.INTER_CUBIC)
    return (np.clip(q, 0, 1) * 255).astype(np.uint8)

@torch.no_grad()
def nafnet(g):
    x = torch.from_numpy(np.repeat(g[None, None], 3, 1)).float().to(device)
    y = net(x).clamp(0, 1)[0].mean(0).cpu().numpy()
    return y

results, samples = [], {}
for r in labels:
    g0 = cv2.imread('inputs/' + r['file'], 0).astype(np.float32) / 255
    truth = r['true_string']
    raw_set = dec_set((g0 * 255).astype(np.uint8)) | dec_set(profile_img(g0))
    row = dict(file=r['file'], set=r['set'], group=r['group'], truth=truth,
               raw_ok=truth in raw_set, wiener_blind_ok=r['wiener_blind_ok'] == 'True')
    wrong = set(raw_set) - {truth}
    for scale in (1, 2):
        g = cv2.resize(g0, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale > 1 else g0
        y = nafnet(g)
        s2d = dec_set((y * 255).astype(np.uint8)); s1d = dec_set(profile_img(y))
        row[f'naf2d_x{scale}'] = truth in s2d
        row[f'nafavg_x{scale}'] = truth in s1d
        wrong |= (s2d | s1d) - {truth}
        if scale == 2: samples[r['file']] = (g0, y)
    row['naf_any'] = any(row[k] for k in row if k.startswith('naf'))
    row['wrong_decodes'] = ';'.join(sorted(wrong))
    results.append(row)

with open('nafnet_zero_shot_results.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(results[0].keys())); w.writeheader(); w.writerows(results)
print('done:', len(results))
""")

md("## 4. Summary: zero-shot NAFNet vs. blind Wiener + Ew")

code("""
import pandas as pd
df = pd.DataFrame(results)
cols = ['raw_ok', 'wiener_blind_ok', 'naf2d_x1', 'naf2d_x2', 'nafavg_x1', 'nafavg_x2', 'naf_any']
for s in ['synthetic', 'real']:
    d = df[df.set == s]
    print(f'\\n=== {s}: {len(d)} codes ===')
    print(d.groupby('group')[cols].sum().astype(int).to_string())
    print('TOTAL', d[cols].sum().astype(int).to_dict())
print('\\nWrong decodes:', (df.wrong_decodes != '').sum())
""")

md("""
## 5. Look at a few outputs
Left: input crop · right: NAFNet output (2× upsampled input). If the bars look sharper but still don't decode,
that suggests the network was trained on natural-image statistics, not binary bar patterns. That's the argument for fine-tuning.
""")

code("""
import matplotlib.pyplot as plt
show = [f for f in samples if 'L4mod' in f][:2] + [f for f in samples if 'IMG_2547' in f.replace('img', 'IMG_')][:2] + [f for f in samples if '2546' in f][:1]
fig, ax = plt.subplots(len(show), 2, figsize=(14, 2.2 * len(show)))
for i, f in enumerate(show):
    g0, y = samples[f]
    ax[i, 0].imshow(g0, cmap='gray', aspect='auto'); ax[i, 0].set_title(f + ' (input)', fontsize=9)
    ax[i, 1].imshow(y, cmap='gray', aspect='auto'); ax[i, 1].set_title('NAFNet zero-shot', fontsize=9)
    for a in ax[i]: a.axis('off')
plt.tight_layout(); plt.savefig('nafnet_examples.png', dpi=150); plt.show()
""")

code("""
from google.colab import files
files.download('nafnet_zero_shot_results.csv'); files.download('nafnet_examples.png')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("nafnet_zero_shot_colab.ipynb", "w"), indent=1)
print("ok", len(cells))
