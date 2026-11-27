#!/usr/bin/env python3
"""Convert a SpecForge-format EAGLE-3 draft (safetensors) for Sarvam-30B into the GGUF that llama.cpp's
`eagle3` arch loads, copying the tokenizer metadata verbatim from the target GGUF (so vocab checks pass).

Mirrors conversion/llama.py's EAGLE-3 path: q/k rows permuted (HF rotate_half -> ggml NORM rope),
midlayer.* -> blk.0.*, hidden_norm -> attn_norm_2, d2t stored as absolute target ids (I64), t2d dropped,
embed_tokens dropped (the draft then uses the target's token_embd).

Extras:
  --extract-layers a,b,c   llama.cpp layer-INPUT ids (= HF layer-output id + 1; n_layer means final pre-norm hidden)
  --vocab-from FILE        take d2t from another SpecForge checkpoint and slice this checkpoint's full-vocab
                           lm_head to those rows (makes a 262k-vocab head cheap)
  --vocab-topk N           keep only the first N entries of that d2t (SpecForge orders d2t by frequency? we sort
                           by target id, so prefer --vocab-ids)
  --vocab-ids FILE         .npy of target token ids to keep (ordered); overrides --vocab-from
  --outtype f16|q8_0       weight type for 2-D matrices (norms stay f32)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "llama.cpp" / "gguf-py"))
import gguf  # noqa: E402

TARGET = Path(__file__).resolve().parents[3] / "models/sarvam-30b-gguf/sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf"


def permute(w, n_head, n_head_kv):
    if n_head_kv is not None and n_head != n_head_kv:
        n_head = n_head_kv
    return (w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("out")
    ap.add_argument("--extract-layers", required=True)
    ap.add_argument("--outtype", default="f16", choices=["f16", "q8_0", "f32"])
    ap.add_argument("--vocab-from", default=None)
    ap.add_argument("--vocab-ids", default=None)
    ap.add_argument("--keep-embd", action="store_true")
    a = ap.parse_args()

    cfg = json.load(open(Path(a.hf_dir) / "config.json"))
    from safetensors import safe_open
    with safe_open(str(Path(a.hf_dir) / "model.safetensors"), "pt") as fh:
        sd = {k: fh.get_tensor(k) for k in fh.keys() if a.keep_embd or "embed_tokens" not in k}
    sd = {k.replace("midlayer.", "layers.0.").replace("model.layers.", "layers."): v for k, v in sd.items()}

    n_head, n_kv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // n_head
    n_embd = cfg["hidden_size"]

    # vocab handling
    d2t_abs = None
    if "d2t" in sd:
        d2t_abs = (sd["d2t"].to(torch.int64) + torch.arange(sd["d2t"].numel())).numpy()
    lm = sd["lm_head.weight"]
    if a.vocab_ids or a.vocab_from:
        assert lm.shape[0] == 262144, "vocab slicing needs a full-vocab lm_head"
        if a.vocab_ids:
            ids = np.load(a.vocab_ids).astype(np.int64)
        else:
            o = load_file(str(Path(a.vocab_from) / "model.safetensors"))
            ids = (o["d2t"].to(torch.int64) + torch.arange(o["d2t"].numel())).numpy()
        lm = lm[torch.from_numpy(ids)]
        d2t_abs = ids
    if d2t_abs is not None:
        assert len(np.unique(d2t_abs)) == len(d2t_abs) and d2t_abs.max() < 262144

    r = gguf.GGUFReader(str(TARGET))
    arch = "eagle3"
    w = gguf.GGUFWriter(a.out, arch)
    w.add_name("sarvam-30b-eagle3-draft")
    w.add_block_count(1)
    w.add_context_length(cfg.get("max_position_embeddings", 131072))
    w.add_embedding_length(n_embd)
    w.add_feed_forward_length(cfg["intermediate_size"])
    w.add_head_count(n_head)
    w.add_head_count_kv(n_kv)
    w.add_key_length(head_dim)
    w.add_value_length(head_dim)
    w.add_rope_dimension_count(head_dim)
    w.add_rope_freq_base(float(cfg.get("rope_theta", 8000000.0)))
    w.add_layer_norm_rms_eps(float(cfg.get("rms_norm_eps", 1e-6)))
    w.add_vocab_size(262144)
    w.add_target_layers([int(x) for x in a.extract_layers.split(",")])
    w.add_target_hidden_size(int(cfg.get("target_hidden_size") or 4096))
    w.add_norm_before_residual(bool(cfg.get("norm_before_residual", False)))
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0 if a.outtype == "q8_0" else gguf.LlamaFileType.MOSTLY_F16)
    # tokenizer: copy verbatim from the target
    for k, f in r.fields.items():
        if not k.startswith("tokenizer."):
            continue
        vt = f.types[0]
        if vt == gguf.GGUFValueType.ARRAY:
            w.add_key_value(k, f.contents(), vt, sub_type=f.types[-1])
        else:
            w.add_key_value(k, f.contents(), vt)

    def put(name, t, mat=True):
        if t.ndim == 2 and a.outtype == "q8_0":
            x = None
        else:
            x = t.float().numpy()
        if x is not None and (not mat or x.ndim == 1 or a.outtype == "f32"):
            w.add_tensor(name, x.astype(np.float32))
        elif a.outtype == "f16":
            w.add_tensor(name, t.half().numpy())
        else:
            q = np.concatenate([gguf.quants.quantize(t[i:i + 8192].float().numpy(), gguf.GGMLQuantizationType.Q8_0)
                                for i in range(0, t.shape[0], 8192)])
            w.add_tensor(name, q, raw_shape=q.shape, raw_dtype=gguf.GGMLQuantizationType.Q8_0)

    L = "layers.0."
    put("fc.weight", sd["fc.weight"])
    put("output_norm.weight", sd["norm.weight"])
    put("output.weight", lm)
    put("blk.0.attn_norm.weight", sd[L + "input_layernorm.weight"])
    put("blk.0.attn_norm_2.weight", sd[L + "hidden_norm.weight"])
    put("blk.0.attn_q.weight", permute(sd[L + "self_attn.q_proj.weight"], n_head, n_head))
    put("blk.0.attn_k.weight", permute(sd[L + "self_attn.k_proj.weight"], n_head, n_kv))
    put("blk.0.attn_v.weight", sd[L + "self_attn.v_proj.weight"])
    put("blk.0.attn_output.weight", sd[L + "self_attn.o_proj.weight"])
    put("blk.0.ffn_norm.weight", sd[L + "post_attention_layernorm.weight"])
    put("blk.0.ffn_gate.weight", sd[L + "mlp.gate_proj.weight"])
    put("blk.0.ffn_up.weight", sd[L + "mlp.up_proj.weight"])
    put("blk.0.ffn_down.weight", sd[L + "mlp.down_proj.weight"])
    if a.keep_embd and "embed_tokens.weight" in sd:
        put("token_embd.weight", sd["embed_tokens.weight"])
    if d2t_abs is not None:
        w.add_tensor("d2t", d2t_abs.astype(np.int64), raw_dtype=gguf.GGMLQuantizationType.I64)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", a.out, "draft vocab", lm.shape[0], "extract", a.extract_layers, "keys:", [k for k in sd if not k.startswith(L)])


if __name__ == "__main__":
    main()
