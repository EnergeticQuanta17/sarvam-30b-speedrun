# Long answers (the blog's speed race)

`scripts/bench/race_client.py`. Two prompts asking for 1,500-2,000 words (Hindi: how the brain works; English: Dyson spheres),
thinking off, 3 runs each, decode tok/s from llama-server's own timings.

- `*_1400.json` + the 1400 rows in `summary.csv`: greedy, capped at 1,400 tokens. These are the race's numbers and texts.
- Uncapped greedy (4,096 tokens): the 2-bit build falls into a repetition loop on both prompts (from token 1,653 in Hindi,
  1,719 in English), and the start build writes the full English essay and then a self-review. Loops are easy for the
  draft head to guess, so those speeds are inflated; they are kept only as a record.
- Sampled (temperature 0.7): slower for both builds and still looped in several runs; not comparable with the greedy benchmark.
