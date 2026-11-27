# results/: small summaries

Raw outputs, logs and profiles are not included. Paths inside these files refer to the original working tree.
CSV columns of `bench.csv` files: tag, mean tok/s, stdev across reps, prompt tok/s, peak VRAM MiB, deterministic, model, server args, env.

| folder | what |
|---|---|
| `reference/` | Output hashes of the 7-prompt run, used by `scripts/bench/check_reference.py` and `scripts/reproduce.sh`. |
| `speed_7prompt/headline_420/` | The 420 t/s headline run with same-session controls (stock vs fine-tuned draft head, before/after the r4f patch). |
| `speed_7prompt/clean_rebuild_check/` | Rebuild from the published patches on a clean checkout: 420.6 t/s, 7/7 identical text. |
| `speed_7prompt/nothing_cut/` | Official-file configs: stock start, patches, draft head, hot-vocab; and the stock-vs-patched text comparison. |
| `speed_7prompt/calculator_grid/` | Speed vs number of output rows (262k/128k/64k/32k), 101 vs 128 experts, no draft head. |
| `speed_112prompt/` | 112-prompt benchmark: every speedrun step (`bench.csv`, `summary_by_split.csv`) and the patch-4 on/off test. |
| `quality/code/` | HumanEval and MBPP for the full model and the cut variants (`score.json` strict, `score_lenient.json`). |
| `quality/translation_tools/` | chrF++ en->hi / hi->en and tool calls (parsed/name/args of 200). `r4f_headA_e3` is the chat-only build as served. |
| `quality/code_safe_variants/` | Attempts to keep code alive with different expert lists (cs4, cs8). They bring code back but cost other skills. |
| `multi_user/` | Aggregate and per-user tok/s for 1-32 users (2 rounds x 256 tokens per user, context max(8192, users x 1024)). |
| `quality/gsm8k/` | GSM8K scores for the full model, the chat-only build and 101 experts alone. |
| `multi_user/hot_vocab/` | Hot-vocab trick with 1-16 users (it helps at 1 user, hurts from 2). |
