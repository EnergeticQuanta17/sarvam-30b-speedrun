# Generate greedy target responses through llama-server and write exact token ids (prompt + response).
# Usage: gen_tokens.py URL PROMPTS.jsonl OUT.bin [n_predict] [max_prompts] [skip_first]
# Round 2: /completion with return_tokens (no logprobs, so backend sampling stays on), 90 s request timeout,
# errors are skipped (fixes the phase-4 stall). Prompt = /apply-template output (includes the closed think block
# when the server has the think-prefill patch), so ids are exactly what the server decodes.
import json, sys, struct, time, urllib.request
url, pf, outp = sys.argv[1:4]
npred = int(sys.argv[4]) if len(sys.argv) > 4 else 256
maxn = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
skip = int(sys.argv[6]) if len(sys.argv) > 6 else 0
import os; IGN = os.environ.get("IGNORE_EOS", "0") == "1"
def post(path, d, timeout=90):
    r = urllib.request.Request(url + path, data=json.dumps(d).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=timeout) as h: return json.loads(h.read())
done = set()
try:
    for l in open(outp + '.ids'): done.add(l.split('\t')[0].strip())
except FileNotFoundError: pass
fo = open(outp, 'ab'); fi = open(outp + '.ids', 'a')
t0 = time.time(); ntok = 0; k = 0; nerr = 0
for i, l in enumerate(open(pf)):
    if i < skip: continue
    d = json.loads(l)
    if k >= maxn: break
    k += 1
    if d['id'] in done: continue
    req = {"messages": d['messages'], "chat_template_kwargs": {"enable_thinking": False}}
    if d.get('tools'): req['tools'] = d['tools']
    try:
        prompt = post('/apply-template', req)['prompt']
        pids = post('/tokenize', {"content": prompt, "add_special": False, "parse_special": True})['tokens']
        if len(pids) > 3000: continue
        q = {"prompt": pids, "n_predict": npred, "temperature": 0, "top_k": 1, "cache_prompt": False, "seed": 0,
             "return_tokens": True, "stream": False, "ignore_eos": IGN}
        r = post('/completion', q)
        rt = r['tokens']
    except Exception as e:
        nerr += 1
        print('ERR', d['id'], repr(e)[:200], flush=True); continue
    toks = pids + rt
    fo.write(struct.pack('<i', len(toks)) + struct.pack(f'<{len(toks)}i', *toks)); fo.flush()
    fi.write(f"{d['id']}\t{len(pids)}\t{len(toks)}\n"); fi.flush()
    ntok += len(toks)
    if k % 50 == 0: print(f'{k} prompts, {ntok} tokens, {nerr} errors, {time.time()-t0:.0f}s', flush=True)
print('done', k, ntok, 'errors', nerr)
