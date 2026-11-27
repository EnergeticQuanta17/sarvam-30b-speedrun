#!/usr/bin/env python3
"""check_reference.py RESULT.json REFERENCE.json : compare the rep-0 output hashes of a bench_server.py run with a
committed reference (results/reference/*.json). Exit 0 if every prompt matches."""
import json, sys
res = json.load(open(sys.argv[1]))
ref = json.load(open(sys.argv[2]))["outputs"]
got = {r["id"]: r["sha"] for r in res["requests"] if r.get("rep", 0) == 0}
ok = 0
for k, v in ref.items():
    if got.get(k) == v:
        ok += 1
    else:
        print(f"  {k}: got {got.get(k)} expected {v}")
print(f"identical {ok}/{len(ref)} to {sys.argv[2]}")
sys.exit(0 if ok == len(ref) else 1)
