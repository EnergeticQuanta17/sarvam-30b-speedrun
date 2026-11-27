#!/usr/bin/env python3
"""Round 4 E (from round 3 E train_r3e.py, + checkpoint/resume, time budget, lean save): regularized EAGLE-3 fine-tune of the sulabh head on compacted captures (g = fc(feat), fc frozen).
Same graph and TTT chain as scripts/phase4/train_eagle3.py / scripts/r2d/e3_ref.py (step k: token t[P+1+k], h = pre_{k-1},
rope pos P+k, keys = step-0 keys <= P plus the diagonal step-1..k keys). Additions:
  - KL(stock || new) on the draft-vocab distribution at every TTT step (frozen stock head copy, same inputs, own h chain)
  - sequence-level 10% hold-out of the new data, plus harness-replay eval (EVAL ONLY, never trained on)
  - optional replay mix of other prefixes (--mix PREFIX:frac)
  - only the response rows carry loss (meta .ids gives plen/total per sequence)
Data prefix files: .g (bf16 raw) or .g8+.gs (fp8 e4m3 + row scale), .tok (int32), .idx (int64 pairs start,n), meta = gen .ids
Usage: train_r3e.py --data P1,P2 --meta M1,M2 --harness PH --harness-meta MH --out DIR [--steps --lr --kl --ttt 4 --accum 4]
"""
import argparse, json, math, os, random, copy
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'phase4'))
from train_eagle3 import rms, rope  # noqa

ROOT = Path('speedrun')
dev = 'cuda'


class Head(torch.nn.Module):
    def __init__(s, sd, cfg, emb):
        super().__init__()
        s.p = torch.nn.ParameterDict({k.replace('.', '__'): torch.nn.Parameter(v.float()) for k, v in sd.items()
                                      if k not in ('d2t', 't2d', 'embed_tokens.weight', 'fc.weight')})
        s.emb = emb
        s.nh, s.nkv = cfg['num_attention_heads'], cfg['num_key_value_heads']
        s.hd = cfg.get('head_dim') or cfg['hidden_size'] // s.nh
        s.theta = cfg.get('rope_theta', 8e6)

    def w(s, k): return s.p[k.replace('.', '__')]

    def chain(s, t, g, steps):
        """t: tokens [n], g: fc output [n-1? use T rows]. Returns list of logits per step [T, Vd]."""
        L = 'midlayer.'
        T = g.shape[0]; ar = torch.arange(T, device=dev); n = t.shape[0]
        Ks, Vs, outs = [], [], []; h = g
        for k in range(steps):
            tk = t[(ar + 1 + k).clamp(max=n - 1)]
            x = torch.cat([rms(s.emb[tk].float(), s.w(L + 'input_layernorm.weight')), rms(h, s.w(L + 'hidden_norm.weight'))], -1)
            q = (x @ s.w(L + 'self_attn.q_proj.weight').T).view(T, s.nh, s.hd).transpose(0, 1)
            kk = (x @ s.w(L + 'self_attn.k_proj.weight').T).view(T, s.nkv, s.hd).transpose(0, 1)
            v = (x @ s.w(L + 'self_attn.v_proj.weight').T).view(T, s.nkv, s.hd).transpose(0, 1)
            q, kk = rope(q[None], ar + k, s.theta, s.hd)[0], rope(kk[None], ar + k, s.theta, s.hd)[0]
            Ks.append(kk); Vs.append(v)
            rep = s.nh // s.nkv
            K = torch.cat(Ks, 1).repeat_interleave(rep, 0); V = torch.cat(Vs, 1).repeat_interleave(rep, 0)
            m = torch.cat([ar[None, :] <= ar[:, None]] + [ar[None, :] == ar[:, None]] * k, 1)
            o = F.scaled_dot_product_attention(q[None], K[None], V[None], attn_mask=m[None, None])[0]
            o = o.transpose(0, 1).reshape(T, -1) @ s.w(L + 'self_attn.o_proj.weight').T
            r = o + h
            y = rms(r, s.w(L + 'post_attention_layernorm.weight'))
            y = (F.silu(y @ s.w(L + 'mlp.gate_proj.weight').T) * (y @ s.w(L + 'mlp.up_proj.weight').T)) @ s.w(L + 'mlp.down_proj.weight').T
            pre = y + r
            outs.append(rms(pre, s.w('norm.weight')) @ s.w('lm_head.weight').T)
            h = pre
        return outs


def load_prefix(pre, meta):
    idx = np.fromfile(pre + '.idx', dtype=np.int64).reshape(-1, 2)
    tok = np.fromfile(pre + '.tok', dtype=np.int32)
    if os.path.exists(pre + '.g'):
        g = np.memmap(pre + '.g', dtype=np.int16, mode='r').reshape(-1, 4096); gs = None
    else:
        g = np.memmap(pre + '.g8', dtype=np.uint8, mode='r').reshape(-1, 4096); gs = np.fromfile(pre + '.gs', dtype=np.float32)
    lines = [l.split('\t') for l in open(meta) if l.strip()]
    assert len(lines) == len(idx), (pre, len(lines), len(idx))
    seqs = []
    for (b, n), ln in zip(idx, lines):
        rlen = int(ln[2]) - int(ln[1])
        seqs.append(dict(g=g, gs=gs, tok=tok, b=int(b), n=int(n), resp0=int(n) - rlen, name=ln[0]))
    return seqs


def get(sq):
    b, n = sq['b'], sq['n']
    if sq['gs'] is None:
        g = torch.from_numpy(np.asarray(sq['g'][b:b + n])).to(dev).view(torch.bfloat16).float()
    else:
        g = torch.from_numpy(np.asarray(sq['g'][b:b + n])).to(dev).view(torch.float8_e4m3fn).float() * torch.from_numpy(sq['gs'][b:b + n]).to(dev)[:, None]
    t = torch.from_numpy(sq['tok'][b:b + n].astype(np.int64)).to(dev)
    return g, t


def targets(t, n, resp0, k, t2d):
    T = n - 2; ar = torch.arange(T, device=dev)
    pos = ar + 2 + k
    valid = (pos < n) & (pos >= max(resp0, 0))
    tgt = torch.full((T,), -100, device=dev, dtype=torch.long)
    tgt[valid] = t2d[t[pos[valid]]]
    tgt[tgt < 0] = -100
    return tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--init', default=str(ROOT / 'models/eagle3_hf/sulabh'))
    ap.add_argument('--vocab-ids', default=str(ROOT / 'models/eagle3/vocabG_32k.npy'))
    ap.add_argument('--data', required=True); ap.add_argument('--meta', required=True)
    ap.add_argument('--mix', default='', help='PREFIX:META:frac comma list (replay data, no hold-out)')
    ap.add_argument('--harness', default=''); ap.add_argument('--harness-meta', default='')
    ap.add_argument('--out', default='')
    ap.add_argument('--steps', type=int, default=2000); ap.add_argument('--ttt', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--kl', type=float, default=0.0)
    ap.add_argument('--accum', type=int, default=4); ap.add_argument('--eval-every', type=int, default=250)
    ap.add_argument('--holdout', type=float, default=0.10); ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--freeze-lm-head', action='store_true')
    ap.add_argument('--ckpt', default='', help='resume dir (trainable params + optimizer + step); resumed if present')
    ap.add_argument('--ckpt-every', type=int, default=500)
    ap.add_argument('--max-minutes', type=float, default=1e9, help='save ckpt and exit(0) w/o DONE after this')
    ap.add_argument('--warmup', type=int, default=50)
    a = ap.parse_args()
    torch.manual_seed(0); random.seed(0)
    cfg = json.load(open(Path(a.init) / 'config.json'))
    with safe_open(str(Path(a.init) / 'model.safetensors'), 'pt') as fh:
        sd = {k: fh.get_tensor(k) for k in fh.keys()}
    ids = torch.from_numpy(np.load(a.vocab_ids)).long()
    if sd['lm_head.weight'].shape[0] != len(ids):
        sd['lm_head.weight'] = sd['lm_head.weight'][ids]
    V = 262144
    t2d = torch.full((V,), -1, dtype=torch.long); t2d[ids] = torch.arange(len(ids)); t2d = t2d.to(dev)
    emb = sd['embed_tokens.weight'].to(dev, torch.bfloat16)
    m = Head(sd, cfg, emb).to(dev)
    m.emb = None
    stock = copy.deepcopy(m).eval()  # frozen reference for KL; bf16 weights, shares the (bf16) embedding with m
    for p in stock.parameters(): p.requires_grad_(False); p.data = p.data.to(torch.bfloat16)
    m.emb = emb; stock.emb = emb
    if a.freeze_lm_head: m.p['lm_head__weight'].requires_grad_(False)

    new = []
    for pre, mf in zip(a.data.split(','), a.meta.split(',')):
        new += load_prefix(pre, mf)
    rnd = random.Random(0); rnd.shuffle(new)
    nh = int(len(new) * a.holdout); ho, tr = new[:nh], new[nh:]
    mix = []
    for spec in filter(None, a.mix.split(',')):
        pre, mf, fr = spec.split(':'); s = load_prefix(pre, mf); rnd.shuffle(s)
        mix += s[:int(len(tr) * float(fr))]
    tr = tr + mix
    har = load_prefix(a.harness, a.harness_meta) if a.harness else []
    print(f'train {len(tr)} seqs (mix {len(mix)}), holdout {len(ho)}, harness {len(har)}, rows {sum(s["n"] for s in tr)}', flush=True)

    def run(model, sq, steps, ref=None):
        g, t = get(sq); n = sq['n']
        outs = model.chain(t, g[:n - 2], steps)
        refs = ref.chain(t, g[:n - 2], steps) if ref is not None else None
        return t, outs, refs

    def evaluate(model, seqs, steps):
        A = np.zeros(steps); C = np.zeros(steps); per = {}
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for sq in seqs:
                t, outs, _ = run(model, sq, steps)
                for k in range(steps):
                    tgt = targets(t, sq['n'], sq['resp0'], k, t2d)
                    # accuracy vs target token over all response positions; out-of-vocab targets count as misses
                    T = sq['n'] - 2; ar = torch.arange(T, device=dev); pos = ar + 2 + k
                    valid = (pos < sq['n']) & (pos >= max(sq['resp0'], 0))
                    hit = ((outs[k].argmax(-1) == tgt) & valid).sum().item(); c = valid.sum().item()
                    A[k] += hit; C[k] += c
                    if k == 0: per[sq['name']] = hit / max(1, c)
        return A / np.maximum(C, 1), per

    if har:
        acc, per = evaluate(stock, har, a.ttt)
        print('harness stock', np.round(acc, 3).tolist(), 'mean_step0_per_prompt', round(float(np.mean(list(per.values()))), 3),
              {k: round(v, 3) for k, v in per.items()}, flush=True)
    acc, _ = evaluate(stock, ho, a.ttt); print('holdout stock', np.round(acc, 3).tolist(), flush=True)
    if a.eval_only: return

    params = [p for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    step = 0; it = 0; order = list(range(len(tr)))
    import time; t_start = time.time()
    if a.out and os.path.exists(Path(a.out) / 'DONE'):
        print('already DONE', a.out); return
    if a.ckpt and os.path.exists(Path(a.ckpt) / 'state.pt'):
        st = torch.load(Path(a.ckpt) / 'state.pt', map_location=dev, weights_only=False)
        for k, v in st['params'].items(): m.p[k].data.copy_(v)
        opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched']); step = st['step']
        rnd.setstate(st['rnd']); print(f'resumed from {a.ckpt} at step {step}', flush=True)

    def save_ckpt():
        if not a.ckpt: return
        os.makedirs(a.ckpt, exist_ok=True)
        st = dict(params={k: v.detach() for k, v in m.p.items()}, opt=opt.state_dict(), sched=sched.state_dict(), step=step, rnd=rnd.getstate())
        torch.save(st, Path(a.ckpt) / 'state.tmp'); os.replace(Path(a.ckpt) / 'state.tmp', Path(a.ckpt) / 'state.pt')
        print(f'ckpt saved at step {step}', flush=True)
    stop = False
    while step < a.steps and not stop:
        rnd.shuffle(order)
        for i in order:
            sq = tr[i]
            with torch.autocast('cuda', dtype=torch.bfloat16):
                t, outs, refs = run(m, sq, a.ttt, stock if a.kl > 0 else None)
                loss = 0
                for k in range(a.ttt):
                    tgt = targets(t, sq['n'], sq['resp0'], k, t2d)
                    lk = F.cross_entropy(outs[k].float(), tgt, ignore_index=-100) if (tgt >= 0).any() else outs[k].sum() * 0
                    if a.kl > 0:
                        sel = torch.arange(len(tgt), device=dev) + 2 + k >= max(sq['resp0'], 0)
                        lp = F.log_softmax(outs[k][sel].float(), -1); lq = F.log_softmax(refs[k][sel].float(), -1)
                        lk = lk + a.kl * (lq.exp() * (lq - lp)).sum(-1).mean()
                    loss = loss + lk * (0.8 ** k)
            (loss / a.accum).backward(); it += 1
            if it % a.accum: continue
            torch.nn.utils.clip_grad_norm_(params, 0.5)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            if step % 50 == 0: print(f'step {step} loss {loss.item():.3f}', flush=True)
            if step % a.eval_every == 0 or step >= a.steps:
                acc, _ = evaluate(m, ho, a.ttt); msg = f'eval {step} holdout {np.round(acc, 3).tolist()}'
                if har:
                    ah, per = evaluate(m, har, a.ttt)
                    msg += f' | harness {np.round(ah, 3).tolist()} mean_step0_per_prompt {np.mean(list(per.values())):.3f} ' + \
                           ' '.join(f'{k}={v:.3f}' for k, v in per.items())
                print(msg, flush=True)
            if step % a.ckpt_every == 0 and step < a.steps: save_ckpt()
            if (time.time() - t_start) / 60 > a.max_minutes and step < a.steps:
                save_ckpt(); print('time budget reached, exiting for resume', flush=True); stop = True; break
            if step >= a.steps: break
    if stop: return
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        out = {k.replace('__', '.'): v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in m.p.items()}
        out['fc.weight'] = sd['fc.weight'].to(torch.bfloat16).contiguous()
        out['d2t'] = (ids - torch.arange(len(ids))).contiguous()
        save_file(out, str(Path(a.out) / 'model.safetensors'))
        c2 = dict(cfg); c2['draft_vocab_size'] = len(ids)
        json.dump(c2, open(Path(a.out) / 'config.json', 'w'), indent=1)
        open(Path(a.out) / 'DONE', 'w').write(str(step))
        if a.ckpt and os.path.exists(Path(a.ckpt) / 'state.pt'): os.remove(Path(a.ckpt) / 'state.pt')
        print('saved', a.out)


if __name__ == '__main__':
    main()
