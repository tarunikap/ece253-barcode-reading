import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import json

ARCH = open(SRC + '/nafnet_arch_src.py').read()
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Fine-tuning NAFNet for barcode motion blur (ECE 253, Method 2)

**Plan**
- **Train** on synthetic blurred/sharp barcode pairs generated on the fly, using random EAN-13 codes, never the 15 printed codes.
- **Test** on the 195 real blurred crops (+10 sharp references). All 15 physical barcodes are held out of training, so this is a split by physical barcode.
- **Start** from the public GoPro weights, then compare no processing vs. Wiener + Ew vs. zero-shot NAFNet vs. fine-tuned NAFNet.

**You need:**
1. `nafnet_final_inputs.zip` (from Claude)
2. `NAFNet-GoPro-width64.pth` (official repo README → NAFNet-GoPro-width64 → gdrive)

**Runtime → Change runtime type → T4 GPU.** With the default settings, training takes about 30–45 min on a T4.
""")

code("""
!apt-get -qq update > /dev/null && apt-get -qq install -y --no-install-recommends libzbar0 > /dev/null
!pip -q install pyzbar python-barcode
import os, csv, zipfile, time, math, random, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from pyzbar.pyzbar import decode
import barcode as pybarcode
print('zbar OK')
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', device, torch.cuda.get_device_name(0) if device == 'cuda' else '')
""")

md("## 1. Settings")
code("""
ITERS      = 2000      # training iterations; lower to 500 for a quick test
BATCH      = 4
PATCH_H, PATCH_W = 128, 384
USE_AMP    = False     # fp16 speed-up; off by default because it made NAFNet produce NaNs
LR         = 1e-4
USE_DRIVE  = True      # read inputs from / save checkpoint + results to Google Drive (survives disconnects)
DRIVE_DIR  = '/content/drive/MyDrive/ece253'
WEIGHTS    = 'NAFNet-GoPro-width64.pth'
SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
""")

md("## 2. Inputs and weights")
code("""
if USE_DRIVE:
    from google.colab import drive
    drive.mount('/content/drive')
    zip_path, w_path, out_dir = f'{DRIVE_DIR}/nafnet_final_inputs.zip', f'{DRIVE_DIR}/{WEIGHTS}', DRIVE_DIR
else:
    from google.colab import files
    print('Upload nafnet_final_inputs.zip and NAFNet-GoPro-width64.pth')
    files.upload()
    zip_path, w_path, out_dir = 'nafnet_final_inputs.zip', WEIGHTS, '.'
with zipfile.ZipFile(zip_path) as z: z.extractall('inputs')
labels = list(csv.DictReader(open('inputs/labels.csv')))
TEST_CODES = {r['true_string'] for r in labels}
print(len(labels), 'real crops;', len(TEST_CODES), 'physical test barcodes (excluded from training)')
""")

md("## 3. NAFNet architecture (same layer names as the official repo)")
code(ARCH + """
def load_net():
    net = NAFNet().to(device)
    sd = torch.load(w_path, map_location='cpu'); sd = sd.get('params', sd)
    net.load_state_dict(sd, strict=True)
    return net
""")

md("""
## 4. Synthetic training pairs
Each pair is a random EAN-13 code with the same geometry and contrast in both images:
- **Size:** 3.2–5 px per module (the real crops are ≈ 4)
- **Look:** random print contrast and a small tilt
- **Blur:** horizontal line blur of 0–7 modules with small angle jitter; 30% of samples use a curved, uneven path like hand shake
- **Other degradations:** light defocus, sensor noise and JPEG compression

The target is the same code without blur, noise or JPEG. Codes that appear on the printed test sheets are never generated.
""")
code("""
def ean_bits(rng):
    while True:
        d = ''.join(str(rng.integers(0, 10)) for _ in range(12))
        full = pybarcode.get('ean13', d).get_fullcode()
        if full not in TEST_CODES:
            return np.array([int(b) for b in pybarcode.get('ean13', d).build()[0]])

def line_kernel(L, theta_deg, curved, rng):
    L = max(L, 1.0); n = int(np.ceil(L)) + 6
    k = np.zeros((n, n), np.float32); c = (n - 1) / 2
    t = np.linspace(-L / 2, L / 2, int(L * 6) + 2)
    th = np.deg2rad(theta_deg)
    bend = rng.uniform(-0.25, 0.25) * L if curved else 0.0
    speed = (1 + rng.uniform(-0.6, 0.6) * np.sin(np.pi * (t / L + 0.5))) if curved else np.ones_like(t)
    for ti, w in zip(t, speed):
        perp = bend * (1 - (2 * ti / L) ** 2)
        x = c + ti * np.cos(th) - perp * np.sin(th); y = c + ti * np.sin(th) + perp * np.cos(th)
        x0, y0 = int(np.floor(x)), int(np.floor(y)); fx, fy = x - x0, y - y0
        for dx, dy, ww in ((0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)), (0, 1, (1-fx)*fy), (1, 1, fx*fy)):
            if 0 <= y0+dy < n and 0 <= x0+dx < n: k[y0+dy, x0+dx] += w * ww
    return k / k.sum()

def make_pair(rng):
    bits = ean_bits(rng)
    quiet = int(rng.integers(9, 14))
    row = np.concatenate([np.zeros(quiet), bits, np.zeros(quiet)])
    HR = 8                                                     # render at 8 px/module, then downsample
    ppm = rng.uniform(3.2, 5.0)
    hr = np.repeat(row, HR).astype(np.float32)
    h_hr = int(PATCH_H * HR / ppm * rng.uniform(1.0, 1.4))
    bar = np.tile(hr, (h_hr, 1))
    pad = int(h_hr * rng.uniform(0.05, 0.25))                  # white above/below like the real crops
    bar = np.pad(bar, ((pad, pad), (0, 0)))
    ang = rng.uniform(-2, 2)
    M = cv2.getRotationMatrix2D((bar.shape[1] / 2, bar.shape[0] / 2), ang, 1.0)
    bar = cv2.warpAffine(bar, M, (bar.shape[1], bar.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
    sc = ppm / HR
    bar = cv2.resize(bar, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    black, white = rng.uniform(0.03, 0.35), rng.uniform(0.70, 0.97)
    sharp = white - (white - black) * bar
    curved = rng.random() < 0.3
    L = rng.uniform(0, 7) * ppm
    k = line_kernel(L, rng.normal(0, 4), curved, rng)
    blur = cv2.filter2D(sharp, -1, k, borderType=cv2.BORDER_REPLICATE)
    sd = rng.uniform(0, 0.8)
    if sd > 0.1: blur = cv2.GaussianBlur(blur, (0, 0), sd)
    blur = blur * rng.uniform(0.9, 1.1) + rng.uniform(-0.05, 0.05)            # exposure jitter
    blur = blur + rng.normal(0, rng.uniform(0.003, 0.03), blur.shape)
    blur = np.clip(blur, 0, 1)
    q = int(rng.integers(70, 96))
    blur = cv2.imdecode(cv2.imencode('.jpg', (blur * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, q])[1], 0) / 255.0
    # random window of PATCH_H x PATCH_W (pad with paper colour if needed)
    def fit(a, val):
        H, W = a.shape
        a = np.pad(a, ((0, max(0, PATCH_H - H)), (0, max(0, PATCH_W - W))), constant_values=val)
        return a
    sharp, blur = fit(sharp, white), fit(blur, white)
    y = rng.integers(0, sharp.shape[0] - PATCH_H + 1); x = rng.integers(0, sharp.shape[1] - PATCH_W + 1)
    return blur[y:y+PATCH_H, x:x+PATCH_W].astype(np.float32), sharp[y:y+PATCH_H, x:x+PATCH_W].astype(np.float32)

class PairSet(torch.utils.data.IterableDataset):
    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(SEED + (wi.id if wi else 0) * 1000 + int(time.time()))
        while True:
            b, s = make_pair(rng)
            yield torch.from_numpy(b)[None].repeat(3, 1, 1), torch.from_numpy(s)[None].repeat(3, 1, 1)

# preview a few pairs
import matplotlib.pyplot as plt
rng = np.random.default_rng(1)
fig, ax = plt.subplots(4, 2, figsize=(12, 5))
for i in range(4):
    b, s = make_pair(rng)
    ax[i, 0].imshow(b, cmap='gray', vmin=0, vmax=1); ax[i, 1].imshow(s, cmap='gray', vmin=0, vmax=1)
    ax[i, 0].axis('off'); ax[i, 1].axis('off')
ax[0, 0].set_title('blurred input'); ax[0, 1].set_title('sharp target'); plt.tight_layout(); plt.show()
""")

md("""
## 5. Evaluation helpers
A code counts as decoded only if pyzbar returns the correct string. Any other string counts as a wrong decode.
We decode the network output directly, and also after averaging along the bars (the same first step as the Wiener pipeline).
""")
code("""
def dec_set(u8):
    out = set()
    for im in (u8, cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]):
        for r in decode(im): out.add(r.data.decode())
    return out

def bar_avg(g):
    h = g.shape[0]; p = g[h // 5: h - h // 5].mean(0)
    p = (p - p.min()) / (p.max() - p.min() + 1e-9)
    q = cv2.resize(np.tile(p, (80, 1)), None, fx=3, fy=1, interpolation=cv2.INTER_CUBIC)
    return (np.clip(q, 0, 1) * 255).astype(np.uint8)

@torch.no_grad()
def restore(net, g):
    net.eval()
    x = torch.from_numpy(np.repeat(g[None, None], 3, 1)).float().to(device)
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(device == 'cuda' and USE_AMP)):
        y = net(x)
    y = torch.nan_to_num(y.float(), nan=1.0)
    return y.clamp(0, 1)[0].mean(0).cpu().numpy()

def evaluate(net, tag):
    res = []
    for r in labels:
        g = cv2.imread('inputs/real/' + r['file'], 0).astype(np.float32) / 255
        y = restore(net, g)
        got = dec_set((y * 255).astype(np.uint8)) | dec_set(bar_avg(y))
        res.append(dict(file=r['file'], shutter=r['shutter'], ok=r['true_string'] in got,
                        wrong=len(got - {r['true_string']}), out=y))
    blurred = [x for x in res if x['shutter'] in ('1/100', '1/50', '1/25')]
    print(f"{tag}: {sum(x['ok'] for x in blurred)}/{len(blurred)} blurred crops decoded, "
          f"{sum(x['wrong'] for x in blurred)} wrong decodes")
    return res
""")

md("## 6. Zero-shot baseline (GoPro weights, no fine-tuning)")
code("""
net = load_net()
res_zero = evaluate(net, 'Zero-shot NAFNet')
""")

md("## 7. Fine-tune")
code("""
net = load_net()                                   # always start fresh from the GoPro weights
loader = torch.utils.data.DataLoader(PairSet(), batch_size=BATCH, num_workers=2)
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=0.0, betas=(0.9, 0.9))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ITERS, eta_min=1e-7)
scaler = torch.amp.GradScaler('cuda', enabled=(device == 'cuda' and USE_AMP))

vrng = np.random.default_rng(123); VAL = []          # fixed synthetic check set (never the test codes)
while len(VAL) < 24:
    b, s_ = make_pair(vrng); VAL.append(b)
def synth_check():
    ok = 0
    for b in VAL:
        y = restore(net, b)
        ok += bool(dec_set((y * 255).astype(np.uint8)) | dec_set(bar_avg(y)))
    return ok
print(f'synthetic check before training: {synth_check()}/{len(VAL)} decode')

net.train(); t0 = time.time(); it = 0; run = None; skipped = 0
for b, s_ in loader:
    b, s_ = b.to(device, non_blocking=True), s_.to(device, non_blocking=True)
    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=(device == 'cuda' and USE_AMP)):
        loss = F.l1_loss(net(b).float(), s_)
    if not torch.isfinite(loss):
        skipped += 1; opt.zero_grad(set_to_none=True)
        if skipped > 20: raise RuntimeError('Loss keeps going NaN: lower LR (e.g. 3e-5) and keep USE_AMP = False')
        continue
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    run = loss.item() if run is None else 0.98 * run + 0.02 * loss.item(); it += 1
    if it % 100 == 0:
        el = time.time() - t0
        print(f'iter {it}/{ITERS}  L1 {run:.4f}  {el/60:.1f} min elapsed, ~{el/it*(ITERS-it)/60:.1f} min left')
    if it % 500 == 0:
        print(f'   synthetic check: {synth_check()}/{len(VAL)} decode'); net.train()
    if it >= ITERS: break

with torch.no_grad():                              # outputs must be finite before we save
    net.eval(); y = net(b[:1].float())
assert torch.isfinite(y).all(), 'Network output contains NaN - do not use this checkpoint'
ckpt = os.path.join(out_dir, 'nafnet_barcode_finetuned.pth')
torch.save({'params': net.state_dict()}, ckpt); print('saved', ckpt, '| skipped NaN steps:', skipped)
""")

md("## 8. Evaluate the fine-tuned model on the real photos")
code("""
res_ft = evaluate(net, 'Fine-tuned NAFNet')
""")

md("## 9. Comparison table (by shutter speed)")
code("""
import pandas as pd
lab = {r['file']: r for r in labels}
rows = []
for z, f in zip(res_zero, res_ft):
    r = lab[z['file']]
    rows.append(dict(file=z['file'], shutter=r['shutter'], no_processing=r['nopro_ok'] == 'True',
                     wiener_ew=r['wiener_ok'] == 'True', nafnet_zero_shot=z['ok'], nafnet_finetuned=f['ok'],
                     zero_shot_wrong=z['wrong'], finetuned_wrong=f['wrong']))
df = pd.DataFrame(rows)
df.to_csv('nafnet_finetune_results.csv', index=False)
df.to_csv(os.path.join(out_dir, 'nafnet_finetune_results.csv'), index=False)
blur = df[df.shutter.isin(['1/100', '1/50', '1/25'])]
cols = ['no_processing', 'wiener_ew', 'nafnet_zero_shot', 'nafnet_finetuned']
tab = blur.groupby('shutter')[cols].mean().mul(100).round(0).reindex(['1/100', '1/50', '1/25'])
tab.loc['ALL'] = blur[cols].mean().mul(100).round(0)
print('Decode rate (%) on 195 real blurred crops'); print(tab.to_string())
print('Wrong decodes  zero-shot:', blur.zero_shot_wrong.sum(), ' fine-tuned:', blur.finetuned_wrong.sum())
""")

md("## 10. Example outputs (input / zero-shot / fine-tuned)")
code("""
import matplotlib.pyplot as plt
pick = [x['file'] for x in res_ft if x['shutter'] == '1/25'][:3] + [x['file'] for x in res_ft if x['shutter'] == '1/50'][:2]
zs = {x['file']: x for x in res_zero}; fs = {x['file']: x for x in res_ft}
fig, ax = plt.subplots(len(pick), 3, figsize=(15, 1.6 * len(pick)))
for i, f in enumerate(pick):
    g = cv2.imread('inputs/real/' + f, 0)
    for j, (im, t) in enumerate([(g, f + ' (input)'), (zs[f]['out'], 'zero-shot ' + ('✓' if zs[f]['ok'] else '✗')),
                                 (fs[f]['out'], 'fine-tuned ' + ('✓' if fs[f]['ok'] else '✗'))]):
        ax[i, j].imshow(im, cmap='gray', vmin=0, vmax=255 if j == 0 else 1, aspect='auto'); ax[i, j].set_title(t, fontsize=9); ax[i, j].axis('off')
plt.tight_layout(); plt.savefig('nafnet_finetune_examples.png', dpi=150)
plt.savefig(os.path.join(out_dir, 'nafnet_finetune_examples.png'), dpi=150); plt.show()
""")
code("""
from google.colab import files
for f in ['nafnet_finetune_results.csv', 'nafnet_finetune_examples.png']: files.download(f)
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(ROOT + '/notebooks/nafnet_finetune_colab.ipynb', 'w'), indent=1)
print('cells', len(cells))
