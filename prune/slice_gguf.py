#!/usr/bin/env python3
"""Build the chat-only Sarvam-30B GGUF from the official Q4_K_M by byte slicing (no requantization).

What it does
  - MoE layers 1-18: keep the experts listed in a keep file (default: experts_keep_k101.txt, 101 of 128 per layer).
    The stacked expert tensors (ffn_gate/up/down_exps), the router rows (ffn_gate_inp) and the expert-selection bias
    (exp_probs_b) are sliced along the expert axis. Each expert is one contiguous byte range, so this is exact.
  - output.weight (the untied lm_head, Q6_K): keep the rows listed in a row file (default: output_rows_128k.txt,
    131,072 of 262,144 rows) and add a `d2t` int64 tensor that maps each kept row back to its token id.
    Token ids do not change; the patched llama.cpp scatters the sliced logits back into the full vocab.
  - Everything else (other tensors, metadata) is copied byte for byte. `<arch>.expert_count` is set to the kept count.

Usage
  python3 slice_gguf.py --in models/sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf --out models/chat_only_k101_v128k.gguf
  Options: --keep FILE | --no-keep (all 128 experts),  --rows FILE | --no-rows (full vocab),  --check-sha (verify the
  default chat-only output against the published sha256),  --gguf-py DIR (use this gguf-py, e.g. llama.cpp/gguf-py).

Byte-identical output needs the same GGUF writer as the original run: the `gguf` package from llama.cpp at commit
a956a852c (`llama.cpp/gguf-py`, version 0.19.0). Pass --gguf-py or set PYTHONPATH. Other versions should give a
working file but may lay out the header differently, so the sha256 can differ.
"""
import argparse, hashlib, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED_SHA256 = "ac6a5591683744d2a7b581c90b8953b2b076de9287f328d8a813a2530a5e3ee3"   # default keep + rows
EXPECTED_SIZE = 15_450_000_000  # approx., for the message only

EXPERT_3D = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight$")
ROUTER = re.compile(r"^blk\.(\d+)\.ffn_gate_inp\.weight$")
BIAS = re.compile(r"^blk\.(\d+)\.exp_probs_b\.bias$")
SKIP_KEYS = {"GGUF.version", "GGUF.tensor_count", "GGUF.kv_count"}


def shard_paths(first: Path):
    m = re.match(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", first.name)
    if not m:
        return [first]
    n = int(m.group(3))
    return [first.with_name(f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf") for i in range(1, n + 1)]


def read_keep(path: Path):
    """Keep file: one line per MoE layer, "<layer> <kept expert id> ...", '#' starts a comment."""
    keep = {}
    for line in path.read_text().splitlines():
        f = line.split("#", 1)[0].split()
        if f:
            keep[int(f[0])] = sorted(set(int(x) for x in f[1:]))
    return keep


def read_rows(path: Path):
    rows = sorted(set(int(x) for x in path.read_text().split()))
    return rows


def sha256_file(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True, type=Path, help="official GGUF (first shard if split)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--keep", type=Path, default=HERE / "experts_keep_k101.txt")
    ap.add_argument("--no-keep", action="store_true", help="keep all experts")
    ap.add_argument("--rows", type=Path, default=HERE / "output_rows_128k.txt")
    ap.add_argument("--no-rows", action="store_true", help="keep the full output layer")
    ap.add_argument("--gguf-py", type=Path, default=os.environ.get("GGUF_PY"), help="path to llama.cpp/gguf-py")
    ap.add_argument("--check-sha", action="store_true", help="compare the output sha256 with the published value")
    a = ap.parse_args()

    if a.gguf_py:
        sys.path.insert(0, str(a.gguf_py))
    import numpy as np
    from gguf import GGUFReader, GGUFWriter, GGUFValueType

    def field_value(field):
        vtype = field.types[0]
        if vtype == GGUFValueType.ARRAY:
            return field.contents(), vtype, (field.types[1] if len(field.types) > 1 else None)
        return field.contents(), vtype, None

    readers = [GGUFReader(p) for p in shard_paths(a.inp)]
    r0 = readers[0]
    arch = r0.fields["general.architecture"].contents()
    n_expert = int(r0.fields[f"{arch}.expert_count"].contents())

    keep = None if a.no_keep else read_keep(a.keep)
    k = n_expert
    if keep:
        ks = {len(v) for v in keep.values()}
        if len(ks) != 1:
            sys.exit(f"unequal kept counts per layer {sorted(ks)}: llama.cpp needs the same count in every MoE layer")
        k = ks.pop()
    rows = None if a.no_rows else read_rows(a.rows)

    w = GGUFWriter(a.out, arch=arch, endianess=r0.endianess)
    w.data_alignment = r0.alignment
    for name, f in r0.fields.items():
        if name in SKIP_KEYS or name.startswith("split.") or name == "general.architecture":
            continue
        val, vt, sub = field_value(f)
        if keep and name == f"{arch}.expert_count":
            val = k
        w.add_key_value(name, val, vt, sub_type=sub)

    plan = []
    d2t = None
    for t in (t for r in readers for t in r.tensors):
        sl = None
        m = re.match(r"^blk\.(\d+)\.", t.name)
        if keep and m and (EXPERT_3D.match(t.name) or ROUTER.match(t.name) or BIAS.match(t.name)):
            il = int(m.group(1))
            assert t.data.shape[0] == n_expert, (t.name, t.data.shape)
            sl = np.asarray(keep[il], dtype=np.int64)
        if rows is not None and t.name == "output.weight":
            sl = np.asarray(rows, dtype=np.int64)
            d2t = sl.copy()
        shape = list(t.data.shape)
        if sl is not None:
            shape[0] = len(sl)
        nb = int(np.prod(shape)) * t.data.dtype.itemsize
        w.add_tensor_info(t.name, shape, t.data.dtype, nb, raw_dtype=t.tensor_type if t.data.dtype == np.uint8 else None)
        plan.append((t, sl))
    if d2t is not None:
        w.add_tensor_info("d2t", [len(d2t)], np.dtype(np.int64), d2t.nbytes)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
    for t, sl in plan:
        w.write_tensor_data(t.data if sl is None else np.ascontiguousarray(t.data[sl]))
    if d2t is not None:
        w.write_tensor_data(d2t)
    w.close()
    print(f"wrote {a.out} {a.out.stat().st_size / 1e9:.3f} GB, experts per layer={k}, "
          f"output rows={len(rows) if rows is not None else 'all'}")

    if a.check_sha:
        default = (not a.no_keep and not a.no_rows and a.keep.resolve() == (HERE / "experts_keep_k101.txt").resolve()
                   and a.rows.resolve() == (HERE / "output_rows_128k.txt").resolve())
        if not default:
            print("--check-sha only applies to the default chat-only build; skipped")
            return 0
        got = sha256_file(a.out)
        print(f"sha256 {got}")
        if got != EXPECTED_SHA256:
            print(f"MISMATCH: expected {EXPECTED_SHA256}. The file may still work; check the gguf package version "
                  f"(use llama.cpp/gguf-py at a956a852c).")
            return 1
        print("sha256 OK (identical to the published chat-only file)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
