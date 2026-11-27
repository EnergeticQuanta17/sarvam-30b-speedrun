#!/usr/bin/env python3
"""Round 2 B vocab ranking for lm_head row slicing. Run from project root with .venv python.
Train (selection) sources, no stage5 eval sets (data/gen, results/stage5, tc_/p50_/probe/samvaad prompts):
  target outputs, weight 8: response part of speedrun/results/phase4/train/gen.bin (non-eval ids, 80% split) and
    speedrun/results/round2_B/gen2.bin (80% split); data/chatcal/resp_*.jsonl (content + tool-call JSON)
  inputs/corpora, weight 1: data/cal/*.txt (all languages, code, math, tool), data/cal/chatcal*.jsonl (rendered chats)
Forced first: all added/control tokens that are not <unused*>, all 256 byte-fallback tokens.
Then by weighted count (+ broad-corpus counts from corpus_counts.py at 25% of the mass); remaining slots by ascending id (BPE merge order ~ tokenizer-training frequency).
Held-out coverage (token-level and sequence-level = fraction of responses fully inside the slice):
  20% split of gen.bin/gen2.bin responses (target), and stage5 base outputs (measurement only).
Writes speedrun/results/round2_B/vocab_rank.json"""
import json, glob, struct, collections, random
from tokenizers import Tokenizer
TOK = "speedrun/models/sarvam_hf_meta/tokenizer.json"
tk = Tokenizer.from_file(TOK); tj = json.load(open(TOK))
V = 262144; ASSIST = tk.token_to_id("<|assistant|>")
BAD = ("tc_", "p50_", "probe", "samvaad")
enc = lambda s: tk.encode(s, add_special_tokens=False).ids
def read_bin(p):
    try: b = open(p, "rb").read(); ids = [l.strip() for l in open(p + ".ids")]
    except FileNotFoundError: return []
    o = 0; out = []
    for i in ids:
        n = struct.unpack_from("<i", b, o)[0]; o += 4; t = list(struct.unpack_from(f"<{n}i", b, o)); o += 4 * n
        if i.startswith(BAD): continue
        j = max(k for k, x in enumerate(t) if x == ASSIST) if ASSIST in t else 0
        out.append((i, t[j + 1:]))
    return out
recs = read_bin("speedrun/results/phase4/train/gen.bin") + read_bin("speedrun/results/round2_B/gen2.bin")
random.Random(0).shuffle(recs); nh = len(recs) // 5
held, train = recs[:nh], recs[nh:]
cnt = collections.Counter()
for _, t in train:
    for _ in range(8): cnt.update(t)
for f in glob.glob("data/chatcal/resp_*.jsonl"):
    for l in open(f):
        r = json.loads(l)
        for k in ("content", "reasoning_content"):
            if r.get(k): cnt.update(enc(r[k]) * 8)
        if r.get("tool_calls"):
            for tc in r["tool_calls"]:
                fn = tc.get("function", {}); cnt.update(enc(fn.get("name", "") + " " + str(fn.get("arguments", ""))) * 8)
for f in glob.glob("data/cal/*.txt"): cnt.update(enc(open(f).read()))
for f in glob.glob("data/cal/chatcal*.jsonl"):
    for l in open(f): cnt.update(enc(json.loads(l)["text"]))
forced = sorted({a["id"] for a in tj["added_tokens"] if not a["content"].startswith("<unused")} |
                {i for s, i in tj["model"]["vocab"].items() if s.startswith("<0x") and len(s) == 6})
unused = {a["id"] for a in tj["added_tokens"] if a["content"].startswith("<unused")}
fs = set(forced)
import numpy as np, os
cc = np.load("speedrun/results/round2_B/corpus_counts.npy") if os.path.exists("speedrun/results/round2_B/corpus_counts.npy") else np.zeros(V)
ptot = sum(cnt.values()); scale = 0.25 * ptot / max(cc.sum(), 1)   # broad corpus (wiki+sangraha) = 25% of the mass
score = np.asarray(cc, float) * scale
for i, c in cnt.items(): score[i] += c
seen = [int(i) for i in np.argsort(-score, kind="stable") if score[i] > 0 and int(i) not in fs and int(i) not in unused]
ss = set(seen)
rest = [i for i in range(V) if i not in fs and i not in ss and i not in unused]
order = forced + seen + rest + sorted(unused)
# held-out sets
hsets = {"heldout_target_gen": [t for _, t in held]}
for f in glob.glob("results/stage5/gen/base/*.jsonl"):
    if "for_scoring" in f: continue
    name = f.split("/")[-1][:-6]; seqs = []
    for l in open(f):
        r = json.loads(l); s = r.get("content") or ""
        if r.get("tool_calls"): s += json.dumps(r["tool_calls"], ensure_ascii=False)
        if s: seqs.append(enc(s))
    hsets["stage5_" + name] = seqs
res = {"n_forced": len(forced), "n_seen": len(seen), "train_tokens": sum(cnt.values()), "n_train_seq": len(train),
       "n_held_seq": len(held), "order": order, "coverage": {}}
rank = {t: r for r, t in enumerate(order)}
for n in (32768, 49152, 65536, 81920, 98304, 114688, 131072):
    c = {}
    for k, seqs in hsets.items():
        toks = [x for s in seqs for x in s]
        if not toks: continue
        c[k] = {"tok": round(sum(rank[x] < n for x in toks) / len(toks), 5),
                "seq": round(sum(all(rank[x] < n for x in s) for s in seqs) / len(seqs), 4)}
    res["coverage"][n] = c
json.dump(res, open("speedrun/results/round2_B/vocab_rank.json", "w"))
print("forced", len(forced), "seen", len(seen), "train tok", res["train_tokens"], "train seq", len(train), "held", len(held))
for n, c in res["coverage"].items():
    print(n, " ".join(f"{k.replace('stage5_','')}={v['tok']:.4f}/{v['seq']:.3f}" for k, v in c.items()))
