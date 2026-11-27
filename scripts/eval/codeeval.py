#!/usr/bin/env python3
"""Code-generation eval for a running llama-server (Blog B).

gen:   codeeval.py gen   --url http://127.0.0.1:18300 --out DIR [--sets humaneval,mbpp] [--max-tokens 768]
score: codeeval.py score DIR            (CPU; runs each program in a subprocess with a timeout)

Greedy, reasoning off, one request per problem. HumanEval (164) and MBPP sanitized test (257), pass@1.
Writes DIR/gen_<set>.jsonl (prompt id, raw reply, extracted code, timings) and DIR/score.json.
Programs run with `python3 -I` in a throwaway temp dir with a 10 s timeout (standard HumanEval/MBPP practice).
WARNING: `score` executes model-written code on this machine. Run it in a container or VM if that is a concern.
--lenient (reported separately): keep the longest parsable prefix and only top-level imports/defs/classes/assignments.
"""
import argparse, json, os, re, subprocess, sys, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DATA = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[2] / "data" / "raw")) / "codeeval"  # fetch_data.py


def load(setname):
    f = {"humaneval": "humaneval.jsonl", "mbpp": "mbpp_sanitized_test.jsonl"}[setname]
    return [json.loads(l) for l in open(DATA / f)]


def make_prompt(setname, r):
    if setname == "humaneval":
        return ("Complete the following Python function. Reply with the complete function, including the signature "
                "and any imports it needs, in a single ```python code block.\n\n```python\n" + r["prompt"] + "```")
    return (r["prompt"].strip() + "\nYour code should pass this test:\n" + r["test_list"][0] +
            "\nReply with the complete Python code in a single ```python code block.")


def extract(text):
    blocks = re.findall(r"```(?:python|py|Python)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len)
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.S)  # unterminated block (hit max tokens)
    return m.group(1) if m else text


def post(url, payload, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def gen(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for s in a.sets.split(","):
        f = out / f"gen_{s}.jsonl"
        done = set()
        if f.exists():
            done = {json.loads(l)["task_id"] for l in open(f)}
        rows = load(s)
        t0 = time.time()
        with open(f, "a") as fo:
            for r in rows:
                tid = str(r["task_id"])
                if tid in done:
                    continue
                payload = {"messages": [{"role": "user", "content": make_prompt(s, r)}], "max_tokens": a.max_tokens,
                           "n_predict": a.max_tokens, "temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0,
                           "seed": 0, "cache_prompt": False, "chat_template_kwargs": {"enable_thinking": False}}
                resp = post(a.url + "/v1/chat/completions", payload)
                text = resp["choices"][0]["message"].get("content") or ""
                tm = resp.get("timings", {})
                fo.write(json.dumps({"task_id": tid, "reply": text, "code": extract(text),
                                     "finish": resp["choices"][0].get("finish_reason"),
                                     "n_gen": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"),
                                     "draft_n": tm.get("draft_n"), "draft_n_accepted": tm.get("draft_n_accepted")},
                                    ensure_ascii=False) + "\n")
                fo.flush()
        print(f"[{s}] generated in {time.time() - t0:.0f}s", flush=True)


def program(setname, r, code):
    if setname == "humaneval":
        if f"def {r['entry_point']}" not in code:
            code = r["prompt"] + code
        return code + "\n\n" + r["test"] + f"\n\ncheck({r['entry_point']})\n"
    return "\n".join(r.get("test_imports") or []) + "\n" + code + "\n\n" + "\n".join(r["test_list"]) + "\n"


def lenient(code):
    """Lenient cleanup (reported separately from the strict score): keep the longest line prefix that parses
    (a reply cut by max_tokens ends mid-line), then keep only top-level imports, defs, classes and assignments,
    dropping the model's own asserts, prints and __main__ blocks (looping asserts are what hit max_tokens)."""
    import ast
    lines = code.splitlines(); tree = None
    for n in range(len(lines), 0, -1):
        try:
            tree = ast.parse("\n".join(lines[:n])); break
        except SyntaxError:
            continue
    if tree is None:
        return code
    keep = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)
    tree.body = [b for b in tree.body if isinstance(b, keep)]
    return ast.unparse(tree)


def run_prog(src):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "t.py"; p.write_text(src)
        try:
            r = subprocess.run([sys.executable, "-I", str(p)], cwd=d, capture_output=True, timeout=10,
                               env={"PATH": "/usr/bin:/bin", "HOME": d})
            return r.returncode == 0
        except subprocess.TimeoutExpired:
            return False


def score(a):
    d = Path(a.out); res = {}
    for s in ("humaneval", "mbpp"):
        f = d / f"gen_{s}.jsonl"
        if not f.exists():
            continue
        ref = {str(r["task_id"]): r for r in load(s)}
        gens = [json.loads(l) for l in open(f)]
        srcs = [program(s, ref[g["task_id"]], lenient(g["code"]) if a.lenient else g["code"]) for g in gens]
        with ThreadPoolExecutor(12) as ex:
            ok = list(ex.map(run_prog, srcs))
        per = {g["task_id"]: bool(o) for g, o in zip(gens, ok)}
        tps = [g["tps"] for g in gens if g.get("tps")]
        dn = sum(g.get("draft_n") or 0 for g in gens); da = sum(g.get("draft_n_accepted") or 0 for g in gens)
        res[s] = {"n": len(gens), "pass": sum(ok), "pass_at_1": sum(ok) / max(len(gens), 1),
                  "truncated": sum(g["finish"] == "length" for g in gens),
                  "mean_tps": sum(tps) / len(tps) if tps else None,
                  "accept": da / dn if dn else None, "per_task": per}
        print(f"{d.name}{' [lenient]' if a.lenient else ''} {s}: {sum(ok)}/{len(gens)} = {100 * sum(ok) / max(len(gens), 1):.1f}%  "
              f"(truncated {res[s]['truncated']}, mean {res[s]['mean_tps'] or 0:.0f} tok/s)")
    json.dump(res, open(d / ("score_lenient.json" if a.lenient else "score.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "score"])
    ap.add_argument("out", nargs="?")
    ap.add_argument("--out", dest="out2")
    ap.add_argument("--url", default="http://127.0.0.1:18300")
    ap.add_argument("--sets", default="humaneval,mbpp")
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--lenient", action="store_true", help="score with lenient() cleanup, write score_lenient.json")
    a = ap.parse_args()
    a.out = a.out or a.out2
    gen(a) if a.mode == "gen" else score(a)
