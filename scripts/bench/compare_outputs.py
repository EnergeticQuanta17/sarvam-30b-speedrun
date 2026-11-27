#!/usr/bin/env python3
"""compare_outputs.py A.json B.json : per prompt, are greedy outputs (rep 0) identical; else common-prefix length (chars)."""
import json, sys
a = {r["id"]: r["text"] for r in json.load(open(sys.argv[1]))["requests"] if "text" in r}
b = {r["id"]: r["text"] for r in json.load(open(sys.argv[2]))["requests"] if "text" in r}
same = 0
for k in a:
    if k not in b: continue
    if a[k] == b[k]: same += 1; continue
    n = next((i for i, (x, y) in enumerate(zip(a[k], b[k])) if x != y), min(len(a[k]), len(b[k])))
    print(f"  {k}: differs at char {n}/{len(a[k])}")
print(f"identical {same}/{len(a)}")
