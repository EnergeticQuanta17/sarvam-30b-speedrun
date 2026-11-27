#!/usr/bin/env python3
"""Token counts over a broad corpus sample (wikipedia 20231101 en/hi/kn/ta/te/bn/mr/ml + sangraha verified, 8M chars per file)
for ordering the long tail of the vocab ranking. Writes speedrun/results/round2_B/corpus_counts.npy (int64[262144])."""
import glob, numpy as np, pyarrow.parquet as pq
from tokenizers import Tokenizer
tk = Tokenizer.from_file("speedrun/models/sarvam_hf_meta/tokenizer.json")
cnt = np.zeros(262144, np.int64)
fs = [f for f in glob.glob("data/raw/hfcache/datasets--*/snapshots/*/**/*.parquet", recursive=True) if "wikipedia" in f or "sangraha" in f]
for f in sorted(fs):
    pf = pq.ParquetFile(f); texts = []; n = 0
    for b in pf.iter_batches(batch_size=512, columns=["text"]):
        for t in b.column(0).to_pylist():
            texts.append(t[:20000]); n += len(texts[-1])
        if n > 8_000_000: break
    for i in range(0, len(texts), 256):
        for e in tk.encode_batch(texts[i:i+256], add_special_tokens=False): np.add.at(cnt, e.ids, 1)
    print(f.split("snapshots/")[1][41:], len(texts), n, flush=True)
np.save("speedrun/results/round2_B/corpus_counts.npy", cnt)
print("distinct", (cnt > 0).sum(), "total", cnt.sum())
