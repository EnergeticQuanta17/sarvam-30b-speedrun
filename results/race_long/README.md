# Long answers (the blog's speed race)

`scripts/bench/race_client.py`. Two prompts asking for 1,500-2,000 words (Hindi: how the brain works; English: Dyson spheres),
thinking off, 3 runs each, decode tok/s from llama-server's own timings.

- `*_1400.json` + the 1400 rows in `summary.csv`: greedy, capped at 1,400 tokens. These are the race's numbers and texts.
  The 2-bit build's English answer repeats its previous paragraph word for word from token 1,312.
- Uncapped greedy (4,096 tokens), start build only: it writes the full English essay and then a self-review.
- Sampled (temperature 0.7), start build only: slower and still looped in some runs; not comparable with the greedy benchmark.
