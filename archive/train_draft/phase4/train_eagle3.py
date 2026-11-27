#!/usr/bin/env python3
"""Fine-tune (or train) a SpecForge-format EAGLE-3 head on features captured from the llama.cpp Q4_K_M target
(llama-eagle3-capture). Matches llama.cpp's eagle3 graph exactly:
  g_P = fc(feat_P);  x = concat(rms(emb(t_{P+1}))*w_in, rms(h)*w_hid);  attn(q,k,v from x, rope NEOX-style in HF
  layout) + h residual; ffn; prenorm out -> norm -> lm_head (draft vocab via d2t) predicts t_{P+2}.
Training-time test (TTT, as in EAGLE-3/SpecForge): step k feeds the previous step's prenorm output as h and the
draft's own argmax token, predicting t_{P+2+k}; the attention at step k sees the step-0..k keys of earlier positions
(the cache the draft builds at inference) via a block mask. Loss: CE vs target tokens (greedy self-distillation).
Usage: train_eagle3.py --init HF_DIR --data PREFIX[,PREFIX2] --out OUT_DIR [--steps N --ttt 4 --lr 5e-5 --seq 1024]
"""
import argparse, json, math, os, random, shutil
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file


def rms(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def rope(x, pos, theta, hd):  # x [B,H,T,hd], HF rotate_half
    inv = 1.0 / (theta ** (torch.arange(0, hd, 2, device=x.device).float() / hd))
    f = pos[:, None].float() * inv[None]
    emb = torch.cat([f, f], -1)
    c, s = emb.cos().to(x.dtype), emb.sin().to(x.dtype)
    x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
    return x * c + torch.cat([-x2, x1], -1) * s


class Head(nn.Module):
    def __init__(s, sd, cfg, emb):
        super().__init__()
        s.cfg = cfg
        s.p = nn.ParameterDict({k.replace('.', '__'): nn.Parameter(v.float()) for k, v in sd.items()
                                if k not in ('d2t', 't2d', 'embed_tokens.weight')})
        s.emb = emb  # frozen [V,4096] bf16 on device
        s.nh, s.nkv = cfg['num_attention_heads'], cfg['num_key_value_heads']
        s.hd = cfg.get('head_dim') or cfg['hidden_size'] // s.nh
        s.theta = cfg.get('rope_theta', 8e6)

    def w(s, k):
        return s.p[k.replace('.', '__')]

    def layer(s, tok, h, pos, kv_cache, mask_fn):
        L = 'midlayer.'
        x = torch.cat([rms(s.emb[tok].float(), s.w(L + 'input_layernorm.weight')),
                       rms(h, s.w(L + 'hidden_norm.weight'))], -1)
        T = x.shape[0]
        q = (x @ s.w(L + 'self_attn.q_proj.weight').T).view(T, s.nh, s.hd).transpose(0, 1)
        k = (x @ s.w(L + 'self_attn.k_proj.weight').T).view(T, s.nkv, s.hd).transpose(0, 1)
        v = (x @ s.w(L + 'self_attn.v_proj.weight').T).view(T, s.nkv, s.hd).transpose(0, 1)
        q, k = rope(q[None], pos, s.theta, s.hd)[0], rope(k[None], pos, s.theta, s.hd)[0]
        kv_cache.append((k, v))
        K = torch.cat([c[0] for c in kv_cache], 1); V = torch.cat([c[1] for c in kv_cache], 1)
        rep = s.nh // s.nkv
        K = K.repeat_interleave(rep, 0); V = V.repeat_interleave(rep, 0)
        o = F.scaled_dot_product_attention(q[None], K[None], V[None], attn_mask=mask_fn(T, len(kv_cache))[None, None])[0]
        o = o.transpose(0, 1).reshape(T, -1) @ s.w(L + 'self_attn.o_proj.weight').T
        r = o + h
        y = rms(r, s.w(L + 'post_attention_layernorm.weight'))
        y = (F.silu(y @ s.w(L + 'mlp.gate_proj.weight').T) * (y @ s.w(L + 'mlp.up_proj.weight').T)) @ s.w(L + 'mlp.down_proj.weight').T
        pre = y + r
        logits = rms(pre, s.w('norm.weight')) @ s.w('lm_head.weight').T
        return pre, logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--steps', type=int, default=2000); ap.add_argument('--ttt', type=int, default=4)
    ap.add_argument('--lr', type=float, default=5e-5); ap.add_argument('--seq', type=int, default=768)
    ap.add_argument('--eval-frac', type=float, default=0.03); ap.add_argument('--resp-len', type=int, default=256); ap.add_argument('--vocab-ids', default=None)
    ap.add_argument('--meta', default=None, help='comma list (one per --data prefix) of gen .ids files: id\\tplen\\ttotal')
    a = ap.parse_args()
    dev = 'cuda'
    cfg = json.load(open(Path(a.init) / 'config.json'))
    with safe_open(str(Path(a.init) / 'model.safetensors'), 'pt') as fh:
        sd = {k: fh.get_tensor(k) for k in fh.keys()}
    V = 262144
    if a.vocab_ids:  # slice a full-vocab head to a draft vocab
        ids = torch.from_numpy(np.load(a.vocab_ids)).long()
        sd['lm_head.weight'] = sd['lm_head.weight'][ids]
        sd['d2t'] = ids - torch.arange(len(ids))
    d2t_abs = (sd['d2t'].long() + torch.arange(sd['d2t'].numel())) if 'd2t' in sd else torch.arange(V)
    t2d = torch.full((V,), -1, dtype=torch.long); t2d[d2t_abs] = torch.arange(len(d2t_abs))
    emb = sd['embed_tokens.weight'].to(dev, torch.bfloat16) if 'embed_tokens.weight' in sd else None
    assert emb is not None, 'need embed_tokens (use the full sulabh checkpoint)'
    m = Head(sd, cfg, emb).to(dev)
    t2d = t2d.to(dev)

    # data
    seqs = []
    metas = a.meta.split(',') if a.meta else [None] * len(a.data.split(','))
    for pre, mf in zip(a.data.split(','), metas):
        idx = np.fromfile(pre + '.idx', dtype=np.int64).reshape(-1, 2)
        rl = None
        if mf:
            rl = [int(x.split('\t')[2]) - int(x.split('\t')[1]) for x in open(mf) if x.strip()]
            assert len(rl) >= len(idx), (len(rl), len(idx))
        feat = np.memmap(pre + '.feat', dtype=np.float16, mode='r').reshape(-1, 3 * 4096)
        tok = np.fromfile(pre + '.tok', dtype=np.int32)
        for si, (b, n) in enumerate(idx):
            r = rl[si] if rl else a.resp_len
            for s0 in range(0, n - 8, a.seq):
                seqs.append((feat, tok, b + s0, min(a.seq, n - s0), n - r - s0))
    random.seed(0); random.shuffle(seqs)
    ne = max(4, int(len(seqs) * a.eval_frac)); ev, tr = seqs[:ne], seqs[ne:]
    print(f'{len(tr)} train chunks, {len(ev)} eval chunks, tokens {sum(s[3] for s in seqs)}')

    opt = torch.optim.AdamW([p for p in m.parameters()], lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 50) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))

    def run(chunk, train):
        feat, tok, b, n, resp0 = chunk
        f = torch.from_numpy(np.asarray(feat[b:b + n])).to(dev).float()
        t = torch.from_numpy(tok[b:b + n].astype(np.int64)).to(dev)
        T = n - 2  # positions P = 0..n-3 : input t[P+1], target t[P+2]
        h = f[:T] @ m.w('fc.weight').T
        pos = torch.arange(T, device=dev)
        cur_tok = t[1:T + 1]
        kv = []
        ar = torch.arange(T, device=dev)

        def mask_fn(Tq, nblk):  # block j (step j) keys: step0 causal (k<=q); step j>0: key at pos q-j... diagonal only
            ms = []
            for j in range(nblk):
                if j == 0:
                    ms.append(ar[None, :] <= ar[:, None])
                else:
                    ms.append(ar[None, :] == ar[:, None])
            return torch.cat(ms, 1)
        loss = 0; accs = []
        for k in range(a.ttt):
            tgt = torch.full((T,), -100, device=dev, dtype=torch.long)
            valid = (ar + 2 + k < n) & (ar + 2 + k >= resp0)
            tgt[valid] = t2d[t[(ar + 2 + k)[valid]]]
            tgt[tgt < 0] = -100  # target token outside the draft vocab: no loss
            pre, logits = m.layer(cur_tok, h, pos + k, kv, mask_fn)
            lk = F.cross_entropy(logits.float(), tgt.clamp(min=-100), ignore_index=-100) if (tgt >= 0).any() else logits.sum() * 0
            loss = loss + lk * (0.8 ** k)
            pred = logits.argmax(-1)
            accs.append(((pred == tgt) & (tgt >= 0)).float().sum().item() / max(1, (tgt >= 0).sum().item()))
            # next step (EAGLE-3 TTT): ground-truth next token (a chain only continues when the draft was right),
            # the draft's own prenorm output as h
            cur_tok = t[(ar + 2 + k).clamp(max=n - 1)]
            h = pre
        return loss, accs

    def evaluate():
        m.eval(); A = np.zeros(a.ttt); c = 0
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for ch in ev[:64]:
                _, accs = run(ch, False); A += np.array(accs); c += 1
        m.train(); return A / c

    print('eval before', np.round(evaluate(), 3).tolist(), flush=True)
    step = 0
    while step < a.steps:
        for ch in tr:
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, accs = run(ch, True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                print(f'step {step} loss {loss.item():.3f} acc {np.round(accs, 3).tolist()}', flush=True)
            if step % 500 == 0 or step >= a.steps:
                print('eval', step, np.round(evaluate(), 3).tolist(), flush=True)
            if step >= a.steps:
                break
    os.makedirs(a.out, exist_ok=True)
    out = {k.replace('__', '.'): v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in m.p.items()}
    out['d2t'] = (d2t_abs - torch.arange(len(d2t_abs))).contiguous()
    save_file(out, str(Path(a.out) / 'model.safetensors'))
    c2 = dict(cfg); c2['draft_vocab_size'] = len(d2t_abs)
    json.dump(c2, open(Path(a.out) / 'config.json', 'w'), indent=1)
    print('saved', a.out)


if __name__ == '__main__':
    main()
