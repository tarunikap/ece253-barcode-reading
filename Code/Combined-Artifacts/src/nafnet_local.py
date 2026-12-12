import os as _os, sys as _sys
SRC = _os.path.dirname(_os.path.abspath(__file__)); ROOT = _os.path.dirname(SRC)
_sys.path.insert(0, SRC)
import sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(max(1, torch.get_num_threads()))
device = 'cpu'
exec(open(SRC + '/nafnet_arch_src.py').read())
_net = None
def get_net():
    global _net
    if _net is None:
        _net = NAFNet().eval()
        sd = torch.load(ROOT + '/weights/nafnet_barcode_finetuned.pth', map_location='cpu', weights_only=False)
        _net.load_state_dict(sd.get('params', sd), strict=True)
    return _net
@torch.no_grad()
def nafnet(g):
    x = torch.from_numpy(np.repeat(g[None, None], 3, 1)).float()
    return torch.nan_to_num(get_net()(x), nan=1.0).clamp(0, 1)[0].mean(0).numpy().astype(np.float32)
