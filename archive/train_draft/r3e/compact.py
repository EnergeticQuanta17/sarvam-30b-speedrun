# Compact a capture prefix: g = fc(feat) with the stock sulabh fc (frozen in round 3 E training), stored as bf16 (.g, raw uint16)
# or fp8 e4m3 with a per-row fp32 scale (.g8 + .gs). Usage: compact.py PREFIX [bf16|fp8]
import sys, numpy as np, torch
from safetensors import safe_open
pre = sys.argv[1]; fmt = sys.argv[2] if len(sys.argv) > 2 else 'bf16'
with safe_open('speedrun/models/eagle3_hf/sulabh/model.safetensors', 'pt') as fh:
    W = fh.get_tensor('fc.weight').cuda().float()
feat = np.memmap(pre + '.feat', dtype=np.float16, mode='r').reshape(-1, 3 * 4096)
n = feat.shape[0]
fo = open(pre + ('.g' if fmt == 'bf16' else '.g8'), 'wb'); fs = open(pre + '.gs', 'wb') if fmt == 'fp8' else None
for i in range(0, n, 8192):
    g = torch.from_numpy(np.asarray(feat[i:i + 8192])).cuda().float() @ W.T
    if fmt == 'bf16':
        fo.write(g.to(torch.bfloat16).view(torch.int16).cpu().numpy().tobytes())
    else:
        s = g.abs().amax(-1, keepdim=True).clamp(min=1e-6) / 448.0
        fo.write((g / s).to(torch.float8_e4m3fn).view(torch.uint8).cpu().numpy().tobytes()); fs.write(s.cpu().numpy().astype(np.float32).tobytes())
fo.close(); fs and fs.close()
print('compacted', pre, n, 'rows', fmt)
