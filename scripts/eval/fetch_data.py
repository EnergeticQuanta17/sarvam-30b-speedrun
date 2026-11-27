#!/usr/bin/env python3
"""Download the public eval sets used by codeeval.py and gsm8keval.py into $DATA_DIR (default data/raw).

  HumanEval (164, openai/openai_humaneval, MIT)          -> codeeval/humaneval.jsonl
  MBPP sanitized test (257, google-research-datasets/mbpp, CC-BY-4.0) -> codeeval/mbpp_sanitized_test.jsonl
  GSM8K test (1319, openai/gsm8k main, MIT)                -> gsm8k/test.jsonl  (id, question, answer = the number after ####)

Needs: requests, pandas, pyarrow.
"""
import io, json, os, sys
from pathlib import Path
import pandas as pd
import requests

HF = "https://huggingface.co/datasets"
SRC = {
    "humaneval": f"{HF}/openai/openai_humaneval/resolve/main/openai_humaneval/test-00000-of-00001.parquet",
    "mbpp": f"{HF}/google-research-datasets/mbpp/resolve/main/sanitized/test-00000-of-00001.parquet",
    "gsm8k": f"{HF}/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
}


def parquet(url):
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return pd.read_parquet(io.BytesIO(r.content))


def plain(v):
    return v.tolist() if hasattr(v, "tolist") else v


def write(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps({k: plain(v) for k, v in r.items()}, ensure_ascii=False) + "\n")
    print(f"wrote {path} ({len(rows)} rows)")


def main():
    out = Path(os.environ.get("DATA_DIR", Path(__file__).resolve().parents[2] / "data" / "raw"))
    write(parquet(SRC["humaneval"]).to_dict("records"), out / "codeeval" / "humaneval.jsonl")
    write(parquet(SRC["mbpp"]).to_dict("records"), out / "codeeval" / "mbpp_sanitized_test.jsonl")
    g = parquet(SRC["gsm8k"])
    rows = [{"id": i, "question": q, "answer": a.split("####")[-1].strip().replace(",", "")}
            for i, (q, a) in enumerate(zip(g["question"], g["answer"]))]
    write(rows, out / "gsm8k" / "test.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
