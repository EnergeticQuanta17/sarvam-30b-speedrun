# Round 4 E: a second deployment-like prompt pool (gen4), disjoint from round 3 E's prompts.jsonl.
# Weighted toward the weak harness categories (Hindi/Hinglish chat, en->hi translation) using real samvaad-hi-v1 user turns.
# Same exclusions as round 3: samvaad held-out eval conversations, cal-used rows, data/gen, data/eval, harness-like topics.
# -> speedrun/results/round4_E/prompts4.jsonl
import json, random, re
import pandas as pd
P = 'data/'
R3 = 'speedrun/results/round3_E/prompts.jsonl'
OUT = 'speedrun/results/round4_E/prompts4.jsonl'
random.seed(4)
BAN = re.compile(r'refrigerat|fridge|jaipur|सौर|solar|daily routine|monsoon|merge_intervals|merge interval|ramesh', re.I)
r3 = [json.loads(l) for l in open(R3)]
seen = set(d['messages'][0]['content'] for d in r3); r3ids = set(d['id'] for d in r3)
out = []


def L(f): return [json.loads(l) for l in open(P + f)]


def add(i, cat, content):
    if BAN.search(content) or content in seen or i in r3ids: return
    seen.add(content); out.append({"id": i, "cat": cat, "messages": [{"role": "user", "content": content}]})


# samvaad user turns (en / hi / hinglish real chat)
held = set(d['messages'][0]['content'].strip() for d in L('eval/samvaad_heldout.jsonl'))
used = set(json.load(open(P + 'cal/samvaad_used_row_indices.json')))
df = pd.read_parquet(P + 'raw/hfcache/datasets--sarvamai--samvaad-hi-v1/snapshots/6439910cc9942885e90df1643a9137aecc54aeb5/data/train-00000-of-00001.parquet')
rows = list(range(len(df))); random.shuffle(rows); k = 0
for r in rows:
    if r in used or f'samv_{r}' in r3ids: continue
    m = df.iloc[r]['messages']
    u = m[0]['content'].strip() if len(m) and m[0]['role'] == 'user' else ''
    if not (20 <= len(u) <= 1200) or u in held: continue
    n0 = len(out); add(f'samv4_{r}', 'samvaad', u); k += len(out) - n0
    if k >= 2000: break

# translation (FLORES dev calibration split), new random chunks
par = {l: L(f'cal/par_{l}.jsonl') for l in ['en', 'hi', 'kn', 'ta', 'bn', 'mr', 'te', 'ml']}
lname = {'hi': 'Hindi', 'kn': 'Kannada', 'ta': 'Tamil', 'bn': 'Bengali', 'mr': 'Marathi', 'te': 'Telugu', 'ml': 'Malayalam', 'en': 'English'}
ttpl = ['Translate the following paragraph into {L}. Output only the translation.\n\n{x}', 'Translate into {L}:\n\n{x}',
        'Please translate this text to {L}.\n\n{x}', 'Translate the following text into {L}. Reply with only the translation.\n\n{x}',
        '{x}\n\nTranslate the above into {L}.', 'Can you translate this into {L} for me?\n\n{x}']
N = len(par['en'])
def chunk(lang, i, k): return ' '.join(par[lang][j]['text'] for j in range(i, min(N, i + k)))
for s, t, n in [('en', 'hi', 300), ('hi', 'en', 90), ('en', 'kn', 40), ('en', 'ta', 40), ('kn', 'en', 20), ('ta', 'en', 20),
                ('en', 'bn', 10), ('en', 'mr', 10), ('en', 'te', 10), ('en', 'ml', 10)]:
    for q in range(n):
        i = random.randrange(N - 8); k = random.choice([2, 3, 4, 5, 6, 7, 8])
        add(f'mt4_{s}{t}_{i}_{k}', 'translate', random.choice(ttpl).format(L=lname[t], x=chunk(s, i, k)))

# rewriting (mono texts not used in round 3)
rins = ['Rewrite the following paragraph to make it more formal and professional. Keep all the facts the same.', 'Rewrite this text in simpler language for a young reader.',
        'Fix the grammar and improve the flow of this text without changing its meaning.', 'Shorten this text to about half its length while keeping the key information.',
        'Rewrite this paragraph in a more engaging, conversational style.', 'Turn this text into a short, polite email to a colleague.', 'Paraphrase the following text.',
        'Rewrite this as a short news report.', 'Make this text more concise and clear. Keep the structure mostly unchanged.']
for d in L('cal/mono_en.jsonl'):
    if 'r3rw_' + d['id'] in r3ids or 'r3_' + d['id'] in r3ids: continue
    if random.random() < 0.25: add('r4rw_' + d['id'], 'rewrite', random.choice(rins) + '\n\n' + d['text'][:1600])
hins = ['इस अनुच्छेद को सरल हिंदी में दोबारा लिखिए।', 'इस पाठ को औपचारिक भाषा में फिर से लिखिए।', 'Rewrite this Hindi text more concisely, in Hindi.',
        'इस पाठ का सारांश हिंदी में तीन बिंदुओं में लिखिए।', 'इस अनुच्छेद को एक औपचारिक ईमेल में बदलिए।']
for d in L('cal/mono_hi.jsonl'):
    if 'r3rw_' + d['id'] in r3ids or 'r3_' + d['id'] in r3ids: continue
    if random.random() < 0.12: add('r4rw_' + d['id'], 'rewrite', random.choice(hins) + '\n\n' + d['text'][:1500])

# code edit / explain (ctl_code rows not used in round 3)
cins = ['Explain what this code does.', 'Review this code and suggest improvements.', 'Add docstrings and type hints to this code.', 'Refactor this code to be more readable.',
        'Find possible bugs in this code and fix them.', 'Write unit tests for this code.', 'Explain this code line by line.']
for d in L('cal/ctl_code.jsonl'):
    if 'r3_' + d['id'] in r3ids: continue
    add('r4_' + d['id'], 'code_edit', random.choice(cins) + '\n\n```python\n' + d['text'][:1500] + '\n```')

random.shuffle(out)
with open(OUT, 'w') as f:
    for d in out: f.write(json.dumps(d, ensure_ascii=False) + '\n')
from collections import Counter
print(len(out), Counter(d['cat'] for d in out))
