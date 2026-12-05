#!/usr/bin/env python3
"""fetch_bf16.py OUT_DIR
Download Sarvam's official weights (sarvamai/sarvam-30b, stored as fp32, 128.6 GB) one shard at a time and rewrite each
shard as bf16 (~64 GB in all), so the disk never holds more than one fp32 shard. Resumable.
The low 16 mantissa bits of every fp32 weight are zero (the model is natively bf16), so the rewrite is lossless;
the per-shard count of non-zero low bits is logged to OUT_DIR/convert_log.jsonl.
Needs: torch, safetensors, huggingface_hub."""
import os, sys, json, torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file, save_file
REPO = "sarvamai/sarvam-30b"; OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
for f in ["config.json", "configuration_sarvam_moe.py", "modeling_sarvam_moe.py", "generation_config.json",
          "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja", "model.safetensors.index.json"]:
    if not os.path.exists(f"{OUT}/{f}"):
        p = hf_hub_download(REPO, f, local_dir=OUT + "/_dl"); os.replace(p, f"{OUT}/{f}")
idx = json.load(open(f"{OUT}/model.safetensors.index.json"))
log = open(f"{OUT}/convert_log.jsonl", "a")
for s in sorted(set(idx["weight_map"].values())):
    if os.path.exists(f"{OUT}/{s}"): print("have", s, flush=True); continue
    p = hf_hub_download(REPO, s, local_dir=OUT + "/_dl")
    t = load_file(p); out = {}; lossy = 0; tot = 0
    for k, v in t.items():
        if v.dtype == torch.float32:
            lossy += int(((v.view(torch.int32) & 0xFFFF) != 0).sum()); tot += v.numel()
            out[k] = v.to(torch.bfloat16)
        else: out[k] = v
    save_file(out, f"{OUT}/{s}.tmp", metadata={"format": "pt"}); os.replace(f"{OUT}/{s}.tmp", f"{OUT}/{s}")
    os.remove(p)
    rec = {"shard": s, "tensors": len(t), "elems": tot, "nonzero_low16": lossy}; log.write(json.dumps(rec) + "\n"); log.flush(); print(rec, flush=True)
    del t, out
print("done")
