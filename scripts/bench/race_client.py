#!/usr/bin/env python3
"""Blog B race data: long answers (1,500-2,000 words asked for) for the page's speed race.

race_client.py --url URL --out FILE.json [--reps 3] [--n-predict 4096]

Greedy, thinking off, natural end (ignore_eos false). Records the server's decode tok/s per rep, the draft
acceptance if speculative, rep 0's text and its token pieces (from /tokenize with_pieces), so the page can
replay the answer token by token at the measured speed.
"""
import argparse, json, statistics, time, urllib.request
from pathlib import Path

PROMPTS = {
    "hi_brain": "मानव मस्तिष्क कैसे काम करता है? यह विचारों, यादों, भावनाओं और निर्णयों को कैसे नियंत्रित करता है? "
                "न्यूरॉन्स एक-दूसरे से कैसे संवाद करते हैं और सीखने के दौरान मस्तिष्क में क्या बदलाव होते हैं? "
                "सरल उदाहरणों के साथ विस्तार से समझाइए। कम से कम 1,500–2,000 शब्दों में लिखिए।",
    "en_dyson": "What is a Dyson sphere, and how could an advanced civilization build one around its star? Explain the "
                "science, engineering challenges, energy requirements, and how it could transform humanity's future. "
                "Write at least 1,500–2,000 words.",
}


def post(url, payload, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def pieces(url, text):
    toks = post(url + "/tokenize", {"content": text, "add_special": False, "with_pieces": True})["tokens"]
    out, buf = [], b""
    for t in toks:
        p = t["piece"]
        buf += bytes(p) if isinstance(p, list) else p.encode()
        try:
            out.append(buf.decode()); buf = b""
        except UnicodeDecodeError:
            out.append("")          # partial UTF-8 character: shown with the next token
    if buf:
        out[-1] += buf.decode(errors="replace")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--n-predict", type=int, default=4096)
    ap.add_argument("--temp", type=float, default=0.0, help="0 = greedy; >0 samples with --top-p, seed = rep number")
    ap.add_argument("--top-p", type=float, default=0.95)
    a = ap.parse_args()
    res = {}
    post(a.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 32,
                                          "chat_template_kwargs": {"enable_thinking": False}})  # warmup
    for k, prompt in PROMPTS.items():
        runs = []
        for rep in range(a.reps):
            payload = {"messages": [{"role": "user", "content": prompt}], "max_tokens": a.n_predict,
                       "n_predict": a.n_predict, "temperature": a.temp, "top_k": 1 if a.temp == 0 else 0,
                       "top_p": 1.0 if a.temp == 0 else a.top_p, "min_p": 0.0, "seed": rep if a.temp > 0 else 0, "ignore_eos": False, "cache_prompt": False, "stream": False,
                       "chat_template_kwargs": {"enable_thinking": False}}
            t0 = time.time(); r = post(a.url + "/v1/chat/completions", payload); wall = time.time() - t0
            tm = r.get("timings", {}); txt = r["choices"][0]["message"].get("content") or ""
            runs.append({"tps": tm.get("predicted_per_second"), "n_gen": tm.get("predicted_n"), "wall_s": wall,
                         "draft_n": tm.get("draft_n"), "draft_acc": tm.get("draft_n_accepted"),
                         "finish": r["choices"][0].get("finish_reason"), "text": txt})
            L = [l for l in txt.split("\n") if l.strip()]; runs[-1]["unique_lines"] = f"{len(set(L))}/{len(L)}"
            print(f"lines {len(set(L))}/{len(L)} unique; ", end="")
            print(f"{k} rep{rep}: {tm.get('predicted_n')} tok, {tm.get('predicted_per_second'):.1f} tok/s, "
                  f"words {len(txt.split())}, finish {r['choices'][0].get('finish_reason')}", flush=True)
        dn = sum(r["draft_n"] or 0 for r in runs); da = sum(r["draft_acc"] or 0 for r in runs)
        res[k] = {"prompt": prompt, "tps_mean": statistics.mean(r["tps"] for r in runs),
                  "tps_reps": [r["tps"] for r in runs], "n_gen": runs[0]["n_gen"], "words": len(runs[0]["text"].split()),
                  "accept": (da / dn) if dn else None, "temp": a.temp, "unique_lines": [r["unique_lines"] for r in runs],
                  "n_gen_reps": [r["n_gen"] for r in runs], "same_text": len({r["text"] for r in runs}) == 1,
                  "finish": runs[0]["finish"], "text": runs[0]["text"], "pieces": pieces(a.url, runs[0]["text"])}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
