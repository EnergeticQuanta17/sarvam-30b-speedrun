#!/usr/bin/env python3
"""GSM8K (test, 1319) eval for a running llama-server (Blog B). Greedy, reasoning off, max 768 tokens, exact match on the first "The answer is N" (the model often repeats that line until the token limit).
gen:   gsm8keval.py gen --url URL --out DIR      score: gsm8keval.py score DIR"""
import argparse, json, os, re, time, urllib.request
from pathlib import Path
DATA = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[2] / "data" / "raw")) / "gsm8k" / "test.jsonl"  # fetch_data.py
PROMPT = "Solve this maths problem step by step. End your reply with a final line of the form \"The answer is N.\"\n\n"
def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r: return json.loads(r.read())
NUM = r"-?\d[\d,]*(?:\.\d+)?"
def final_number(t):
    m = re.findall(r"answer is\s*\$?\s*(" + NUM + ")", t, re.I)   # first stated answer
    if m: return m[0].replace(",", "").rstrip(".")
    m = re.findall(NUM, t)
    return m[-1].replace(",", "").rstrip(".") if m else None
def same(a, b):
    try: return abs(float(a) - float(b)) < 1e-6
    except Exception: return False
def gen(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); f = out / "gen.jsonl"
    done = {json.loads(l)["id"] for l in open(f)} if f.exists() else set()
    rows = [json.loads(l) for l in open(DATA)]; t0 = time.time()
    with open(f, "a") as fo:
        for r in rows:
            if r["id"] in done: continue
            p = {"messages": [{"role": "user", "content": PROMPT + r["question"]}], "max_tokens": 768, "n_predict": 768,
                 "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "seed": 0, "cache_prompt": False,
                 "chat_template_kwargs": {"enable_thinking": False}}
            resp = post(a.url + "/v1/chat/completions", p); text = resp["choices"][0]["message"].get("content") or ""
            fo.write(json.dumps({"id": r["id"], "reply": text, "finish": resp["choices"][0].get("finish_reason"),
                                 "n_gen": resp.get("timings", {}).get("predicted_n")}, ensure_ascii=False) + "\n"); fo.flush()
    print(f"generated in {time.time()-t0:.0f}s", flush=True)
def score(a):
    d = Path(a.dir); gold = {r["id"]: r["answer"] for r in map(json.loads, open(DATA))}
    g = [json.loads(l) for l in open(d / "gen.jsonl")]
    ok = sum(same(final_number(x["reply"]), gold[x["id"]]) for x in g); trunc = sum(x["finish"] == "length" for x in g)
    res = {"n": len(g), "correct": ok, "acc": round(100 * ok / len(g), 2), "truncated": trunc}
    json.dump(res, open(d / "score.json", "w")); print(d.name, "gsm8k:", res)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd")
    g = sp.add_parser("gen"); g.add_argument("--url", required=True); g.add_argument("--out", required=True)
    s = sp.add_parser("score"); s.add_argument("dir")
    a = ap.parse_args(); gen(a) if a.cmd == "gen" else score(a)
