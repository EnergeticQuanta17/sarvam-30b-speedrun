#!/usr/bin/env python3
"""Multi-user throughput client (Blog B).

mu_client.py --url URL --users N --out FILE.json [--rounds 2] [--n-predict 256]

N concurrent users; each user sends `rounds` requests back to back, from a 40-prompt pool with a per-user offset so
concurrent requests are different prompts. Greedy, reasoning off, ignore_eos (exactly n_predict tokens each).
Streaming is used to record time-to-first-token. Reports aggregate tok/s = all generated tokens / wall time of the
whole run, and per-user decode tok/s (server timings), TTFT, acceptance if speculative.
"""
import argparse, json, statistics, threading, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def stream_one(url, p, npred):
    payload = {"messages": p["messages"], "max_tokens": npred, "n_predict": npred, "temperature": 0.0, "top_k": 1,
               "top_p": 1.0, "min_p": 0.0, "seed": 0, "ignore_eos": True, "cache_prompt": False, "stream": True,
               "stream_options": {"include_usage": True}, "timings_per_token": False,
               "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; timings = {}; ntok = 0
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            j = json.loads(d)
            ch = j.get("choices") or []
            if ch and (ch[0].get("delta") or {}).get("content"):
                if ttft is None:
                    ttft = time.time() - t0
            if "timings" in j:
                timings = j["timings"]
            if j.get("usage"):
                ntok = j["usage"].get("completion_tokens", ntok)
    return {"id": p["id"], "wall": time.time() - t0, "ttft": ttft, "n_gen": timings.get("predicted_n", ntok),
            "tps": timings.get("predicted_per_second"), "draft_n": timings.get("draft_n"),
            "draft_n_accepted": timings.get("draft_n_accepted"), "t_start": t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18300")
    ap.add_argument("--users", type=int, required=True)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--prompts", default=str(HERE / "mu_prompts.jsonl"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = [json.loads(l) for l in open(a.prompts)]
    # warmup with a prompt from the pool's end (not timed)
    stream_one(a.url, pool[-1], 32)
    recs = []; lock = threading.Lock()

    def user(u):
        for k in range(a.rounds):
            p = pool[(u * 7 + k * 3) % len(pool)]
            r = stream_one(a.url, p, a.n_predict); r["user"] = u; r["round"] = k
            with lock:
                recs.append(r)

    T0 = time.time()
    th = [threading.Thread(target=user, args=(u,)) for u in range(a.users)]
    [t.start() for t in th]; [t.join() for t in th]
    T = time.time() - T0
    tot = sum(r["n_gen"] or 0 for r in recs)
    dn = sum(r["draft_n"] or 0 for r in recs); da = sum(r["draft_n_accepted"] or 0 for r in recs)
    tps = [r["tps"] for r in recs if r["tps"]]; ttft = [r["ttft"] for r in recs if r["ttft"] is not None]
    s = {"users": a.users, "rounds": a.rounds, "requests": len(recs), "tokens": tot, "wall_s": T,
         "aggregate_tps": tot / T, "per_user_tps_mean": statistics.mean(tps) if tps else None,
         "per_user_tps_min": min(tps) if tps else None, "ttft_mean_s": statistics.mean(ttft) if ttft else None,
         "ttft_max_s": max(ttft) if ttft else None, "accept": da / dn if dn else None}
    json.dump({"summary": s, "requests": recs}, open(a.out, "w"), indent=1)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
