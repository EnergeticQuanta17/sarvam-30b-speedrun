#!/usr/bin/env python3
"""Speedrun benchmark client for a running llama-server.

Usage: bench_server.py --url http://127.0.0.1:18300 --out results/x.json [--reps 3] [--n-predict 256]
                       [--prompts prompts.jsonl] [--categories en_chat,code] [--thinking off] [--extra '{"k":v}']

Greedy (temperature 0, top_k 1, seed 0), ignore_eos=true so every request generates exactly n_predict tokens.
Reasoning off (chat_template_kwargs.enable_thinking=false) unless --thinking on.
One warmup request (not timed), then reps x prompts. Records the server's own timings per request
(predicted_per_second, prompt_per_second, predicted_n, draft_n / draft_n_accepted if present) and the output text
(rep 0 only, plus a per-rep hash) for losslessness checks.
"""
import argparse, hashlib, json, statistics, sys, time, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def post(url, payload, timeout=600):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_one(base, p, a):
    payload = {
        "messages": p["messages"], "max_tokens": a.n_predict, "n_predict": a.n_predict,
        "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0, "seed": 0, "ignore_eos": True,
        "cache_prompt": False, "stream": False,
        "chat_template_kwargs": {"enable_thinking": a.thinking == "on"},
    }
    payload.update(json.loads(a.extra))
    t0 = time.time()
    r = post(base + "/v1/chat/completions", payload)
    wall = time.time() - t0
    msg = r["choices"][0]["message"]
    text = (msg.get("reasoning_content") or "") + "\x00" + (msg.get("content") or "")
    tm = r.get("timings", {})
    rec = {"id": p["id"], "category": p["category"], "wall_s": wall,
           "tg_tps": tm.get("predicted_per_second"), "pp_tps": tm.get("prompt_per_second"),
           "n_gen": tm.get("predicted_n"), "n_prompt": tm.get("prompt_n"),
           "gen_ms": tm.get("predicted_ms"), "prompt_ms": tm.get("prompt_ms"),
           "finish": r["choices"][0].get("finish_reason"),
           "sha": hashlib.sha1(text.encode()).hexdigest()[:16], "text": text}
    for k in ("draft_n", "draft_n_accepted"):
        if k in tm:
            rec[k] = tm[k]
    return rec


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:18300")
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--prompts", default=str(HERE / "prompts.jsonl"))
    ap.add_argument("--categories", default="", help="comma list; default all")
    ap.add_argument("--thinking", default="off")
    ap.add_argument("--extra", default="{}", help="JSON merged into each request")
    ap.add_argument("--tag", default="")
    ap.add_argument("--warmup", default="", help="jsonl whose first prompt is used for warmup (default: first benchmark prompt)")
    a = ap.parse_args()
    prompts = [json.loads(l) for l in open(a.prompts) if l.strip()]
    if a.categories:
        cats = set(a.categories.split(","))
        prompts = [p for p in prompts if p["category"] in cats]
    wp = json.loads(open(a.warmup).readline()) if a.warmup else prompts[0]
    run_one(a.url, wp, a)  # warmup (a held-out prompt avoids priming n-gram pools with a benchmark prompt)
    recs = []
    for rep in range(a.reps):
        for p in prompts:
            r = run_one(a.url, p, a)
            r["rep"] = rep
            if rep > 0:
                r.pop("text")
            recs.append(r)
    # per-rep overall mean (mean over prompts), then mean/stdev across reps
    rep_means = [statistics.mean([r["tg_tps"] for r in recs if r["rep"] == k]) for k in range(a.reps)]
    summ = {"tag": a.tag, "n_predict": a.n_predict, "reps": a.reps,
            "tg_mean": statistics.mean(rep_means), "tg_rep_stdev": statistics.stdev(rep_means) if a.reps > 1 else 0,
            "tg_all": ms([r["tg_tps"] for r in recs]), "pp_all": ms([r["pp_tps"] for r in recs]),
            "per_category": {}, "deterministic": True}
    for c in dict.fromkeys(p["category"] for p in prompts):
        rr = [r for r in recs if r["category"] == c]
        d = {"tg": ms([r["tg_tps"] for r in rr]), "pp": ms([r["pp_tps"] for r in rr])}
        if any("draft_n" in r for r in rr):
            dn = sum(r.get("draft_n", 0) for r in rr); da = sum(r.get("draft_n_accepted", 0) for r in rr)
            d["draft_n"], d["draft_acc"] = dn, da
            d["accept_rate"] = da / dn if dn else None
        summ["per_category"][c] = d
    for p in prompts:
        shas = {r["sha"] for r in recs if r["id"] == p["id"]}
        if len(shas) > 1:
            summ["deterministic"] = False
    short = [r["id"] for r in recs if r["n_gen"] != a.n_predict]
    if short:
        summ["short_generations"] = sorted(set(short))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summ, "requests": recs}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(f"[{a.tag}] tg {summ['tg_mean']:.1f} +- {summ['tg_rep_stdev']:.1f} t/s (reps {a.reps}, n={a.n_predict}), "
          f"pp {summ['pp_all'][0]:.0f} t/s, deterministic={summ['deterministic']}")
    for c, d in summ["per_category"].items():
        extra = f" acc {d['accept_rate']:.2f}" if d.get("accept_rate") is not None else ""
        print(f"   {c:10s} tg {d['tg'][0]:7.1f} +- {d['tg'][1]:5.1f}{extra}")


if __name__ == "__main__":
    main()
