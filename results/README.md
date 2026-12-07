# results/: small summaries

Raw outputs, logs and profiles are not included. Paths inside these files refer to the original working tree.
CSV columns of `bench.csv` files: tag, mean tok/s, stdev across reps, prompt tok/s, peak VRAM MiB, deterministic, model, server args, env.

| folder | what |
|---|---|
| `reference/` | Output hashes of the 7-prompt run, used by `scripts/bench/check_reference.py` and `scripts/reproduce.sh`. |
| `speed_7prompt/clean_rebuild_check/` | Rebuild from the published patches on a clean checkout: 420.6 t/s, 7/7 identical text. |
| `speed_7prompt/nothing_cut/` | Official-file configs: stock start, patches, draft head, hot-vocab; and the stock-vs-patched text comparison. |
| `speed_7prompt/calculator_grid/` | Speed vs number of output rows (262k/128k/64k/32k), 101 vs 128 experts, no draft head. |
| `speed_112prompt/` | 112-prompt benchmark: every speedrun step (`bench.csv`, `summary_105_dedup.csv`) and the patch-4 on/off test. |
| `quality/code/` | HumanEval and MBPP for the full model and the cut variants (`score.json` strict, `score_lenient.json`). |
| `quality/translation_tools/` | chrF++ en->hi / hi->en and tool calls (parsed/name/args of 200). `r4f_headA_e3` is the chat-only build as served. |
| `multi_user/` | Aggregate and per-user tok/s, 1-32 users for the 4-bit builds and 1-128 for the 2-bit build (2 rounds x 256 tokens per user, context max(8192, users x 1024)). |
| `multi_user/plateau_profile/` | Kernel profiles at 4/8/16/32 users explaining why 8 and 16 users give the same total. |
| `quality/two_bit/` | The 2-bit IQ2_M build: HumanEval/MBPP, GSM8K, translation and tool calls. |
| `context/` | Generation speed vs conversation length, up to the 131k-token context. |
| `race_long/` | The long-answer race: speed and text of the start build and the 2-bit build. |
| `quality/gsm8k/` | GSM8K scores for the full model, the chat-only build and 101 experts alone. |
| `multi_user/hot_vocab/` | Hot-vocab trick with 1-16 users (it helps at 1 user, hurts from 2). |
