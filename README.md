# Sarvam-30B speedrun

How fast can one person chat with [Sarvam-30B](https://huggingface.co/sarvamai/sarvam-30b-gguf) on a single
16 GB consumer GPU (RTX 5070 Ti)? This repo has everything needed to repeat the answer: a small patch stack for
llama.cpp, a fine-tuned EAGLE-3 draft head, the benchmark, and the lists and script for the pruned build.

Sarvam's official 4-bit file (Q4_K_M, 19.6 GB) does not fit in 16 GB. Three setups came out of this:

- **2-bit (headline): 432 tokens/s.** An IQ2_M file of the whole model (all 128 experts, full vocabulary, 11.0 GB) on the
  patched engine with the draft head. Everything fits on the GPU, with ~5 GB left for conversations.
- **Nothing cut, 4-bit: 310 tokens/s.** The official file as it is. Expert weights stay in pinned host RAM and a GPU
  cache holds the busy ones. Every speed-up in it is lossless.
- **Chat-only build, 4-bit: 414 tokens/s.** Keeps 101 of 128 experts per MoE layer and 131,072 of 262,144 output rows of
  the official file, so it fits on the GPU. It loses coding and maths (see the table below); the 2-bit file replaced it.

Blog post: coming soon. Full research log: [docs/REPORT.md](docs/REPORT.md).

## Results

Single user, greedy decoding, reasoning off, llama-server, RTX 5070 Ti 16 GB. Generation speed in tokens per second:
the mean over the 89 non-code prompts of the 105-prompt benchmark (`scripts/bench/speed112.jsonl`, which holds 7 prompts
twice; real user questions, FLORES translations, English/Hindi chat, rewrites; natural-length answers up to 512 tokens,
3 reps, fresh server per row).

| setup | model file | tok/s | peak VRAM (MiB) |
|---|---|---:|---:|
| start: stock llama.cpp, GPU expert cache (`-cmoe --moe-cache-mib 13000`), mmap | official Q4_K_M (19.6 GB) | 233.8 | 15,538 |
| usual recipe: stock llama.cpp, `--n-cpu-moe 5` | official Q4_K_M | 151.5 | 15,430 |
| nothing cut: patches + pinned expert cache + draft head | official Q4_K_M | 309.5 | 15,396 |
| 2-bit: stock llama.cpp, all on GPU | IQ2_M (11.0 GB) | 320.0 | 10,798 |
| 2-bit: patches, no draft head | IQ2_M | 343.8 | 10,798 |
| 2-bit: patches + hot-vocab trick, no draft head (identical text) | IQ2_M | 384.1 | 10,805 |
| **2-bit: patches + draft head (headline)** | IQ2_M | **432.2** | 11,074 |
| chat-only build: patches + draft head | sliced (15.45 GB) | 413.9 | 15,148 |

Every row, with all-prompt / non-code / code splits: `results/speed_112prompt/summary_105_dedup.csv` (recomputed by one
script; it lands within 0.5% of the numbers above, which the blog averaged slightly differently).

- **Draft head:** it changes speed only. The text is decided by the main model's own check of each guessed token.
  Guessing more than one token ahead is slower on this MoE model (2-bit: 432 / 415 / 366 / 320 / 292 tok/s for 1-5 ahead),
  because every extra checked token can pick different experts (checking 4 tokens costs 1.43x one step).
- **Hot-vocab trick with the draft head** on the 2-bit file: under 2% faster on chat, 18% slower on code, and not
  byte-identical, so the headline leaves it out (`results/speed_112prompt/iq2m_hot_identity.txt`).
- **Code prompts** are left out of the means: the chat-only build "runs" them at 480 t/s because it mostly repeats itself,
  which the draft head guesses easily.
- The chat-only number was reproduced from these patches on a clean llama.cpp checkout: 420.6 t/s on the 7-prompt set,
  with output text identical to the original build (`results/speed_7prompt/clean_rebuild_check/`).
- Fine print on "same text": the patched kernels round a little differently from stock llama.cpp, so on the full model
  the text differs from stock llama.cpp after some characters (`results/speed_7prompt/nothing_cut/text_vs_stock_bisect.txt`).
  Speculative decoding in llama.cpp is also not byte-identical to plain greedy decoding. Both are rounding effects.

### Long answers

Asked for 1,500-2,000 words and capped at 1,400 tokens (greedy, 3 runs): the start build writes 241 tok/s (Hindi) and
244 (English), the 2-bit headline build 408 and 405. Past ~1,650 tokens the 2-bit build's greedy answers fall into a
repetition loop on both prompts. Details: `results/race_long/`.

## Quality: what each way of fitting the card costs

Same patched engine. Greedy, reasoning off.

| skill | test | full 4-bit | 2-bit IQ2_M | chat-only |
|---|---|---:|---:|---:|
| code | HumanEval pass@1 (164) | 79.3% | 72.0% | **1.2%** |
| code | MBPP sanitized, lenient (257) | 72.4% | 71.6% | **3.9%** |
| maths | GSM8K test (1,319), first stated answer | 88.2% | 85.2% | **40.2%** |
| translation | English → Hindi, chrF++ | 51.6–52.0 | 49.0 | 51.26 |
| translation | Hindi → English, chrF++ | 59.5 | 59.9 | 59.76 |
| tool calls | 200 prompts, fully right | 119 | 129 | 120 |

The chat-only expert list was picked with chat, translation and tool-call text, no code; code is what broke (all experts but
128k rows: HumanEval 56.7%; 101 experts with all rows: 3.0%). Details: `results/quality/`, `docs/REPORT.md`.

## Many users

`results/multi_user/multi_user_2bit.csv` (2-bit, 3 reps per point) and `results/multi_user/multi_user.csv` (4-bit builds).
llama-server with one slot per user (`-np N -c N*1024`), 2 x 256-token answers per user, total tok/s:

| users | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-bit, no draft (median of 3) | 333 | 586 | 742 | 972 | 982 | 1,345 | 1,862 | 2,290 |
| 2-bit + draft head | 390 | 499 | 633 | 695 | 872 | 1,070 | | |
| full 4-bit, expert cache | 237 | 406 | 496 | 593 | 577 | out of memory | | |
| chat-only, no draft | 342 | 645 | 758 | 897 | 1,210 | 1,622 | | |

At 128 users the 2-bit build gives each user 20 tok/s (first token in ~2 s) and peaks at 13,169 MiB. Turn the draft head off
for more than one user.

## Requirements

- Linux, an NVIDIA GPU with 16 GB VRAM, a CUDA toolkit (nvcc) and driver, cmake, a C++ compiler, git, curl
- about 32 GB RAM (the nothing-cut setup keeps the expert weights, most of the 19.6 GB file, in pinned host memory)
- about 40 GB free disk (official file 19.6 GB + chat-only file 15.45 GB + build), 11 GB more for the 2-bit file
- python3 with `pip install -r requirements.txt`

The numbers above were measured on an RTX 5070 Ti (sm_120, CUDA arch `120a-real`). For another GPU set
`CUDA_ARCH` (for example `native`). Expect different speeds there.

## Reproduce in 3 commands

```
git clone https://github.com/EnergeticQuanta17/sarvam-30b-speedrun && cd sarvam-30b-speedrun
pip install -r requirements.txt
bash scripts/reproduce.sh
```

`reproduce.sh` checks the machine, downloads the official Q4_K_M, clones llama.cpp at `a956a852c`, applies
`patches/`, builds llama-server with CUDA, cuts the chat-only file (and checks its sha256), runs the 7-prompt
benchmark, and compares the output hashes with `results/reference/chat_only_7prompt.json`.
Each step is skipped if its output already exists. All paths and settings are in `scripts/config.sh`.
`TWOBIT=1 bash scripts/reproduce.sh` also downloads the 2-bit file (11.0 GB, checks its sha256) and benchmarks it
(add `BENCH112=1` for the 105-prompt set).

**Draft head:** `reproduce.sh` downloads the fine-tuned EAGLE-3 head from this repo's
[v1.0 release](https://github.com/EnergeticQuanta17/sarvam-30b-speedrun/releases/tag/v1.0) to
`models/eagle3_headA_v32_q4k.gguf` (sha256 `e7b7b6b399110d67f6f364b0ecf3bdb875fa61afb69850a92b78eed8deae85ed`).
How it was trained: `archive/train_draft/`.

## Run it

```
scripts/run_server_2bit.sh            # 2-bit IQ2_M, all on GPU (headline)
scripts/run_server_chat_only.sh       # chat-only build, all on GPU
scripts/run_server_nothing_cut.sh     # official file + GPU expert cache, nothing cut
```
Each serves an OpenAI-style API on `http://127.0.0.1:18300/v1/chat/completions` (`PORT` to change).
The flags are the ones used for the measurements (`scripts/config.sh`).

## What is in here

| path | contents |
|---|---|
| `patches/` | the llama.cpp patch stack (base commit `a956a852c`) and what each patch does |
| `prune/` | expert keep list, output-row list, `slice_gguf.py` (cuts the chat-only file, checks sha256 `ac6a5591…3ee3`) |
| `scripts/` | `reproduce.sh`, server scripts, `config.sh`; `bench/` benchmark client and prompt sets; `eval/` code, GSM8K and multi-user clients |
| `results/` | small summaries: speed CSVs, quality scores, multi-user, reference output hashes |
| `docs/` | the full research log (`REPORT.md`) |
| `archive/` | draft-head training and vocab-selection scripts, kept for reference (not runnable as is) |

## Benchmarks and evals

```
source scripts/config.sh
scripts/bench/bench_server.sh "$CHAT_GGUF" chat "$CHAT_ARGS"                         # 7 prompts x 256 tokens
NPRED=512 scripts/bench/bench_server.sh "$CHAT_GGUF" chat112 "$CHAT_ARGS" \
  --prompts scripts/bench/speed112.jsonl --extra '{"ignore_eos": false}'               # 112 prompts, natural length
python3 scripts/bench/check_reference.py results/local/chat.json results/reference/chat_only_7prompt.json

python3 scripts/eval/fetch_data.py                                                   # HumanEval, MBPP, GSM8K -> data/raw
scripts/run_server_chat_only.sh &                                                    # then, against the running server:
python3 scripts/eval/codeeval.py gen --url http://127.0.0.1:18300 --out results/local/code && python3 scripts/eval/codeeval.py score results/local/code
python3 scripts/eval/gsm8keval.py gen --url http://127.0.0.1:18300 --out results/local/gsm8k && python3 scripts/eval/gsm8keval.py score results/local/gsm8k
```
`codeeval.py score` runs model-written code on your machine (in a temp dir with a timeout). Use a container if that worries you.
Multi-user runs need the server started with `-np N -c <N x 1024, at least 8192>`; then `scripts/eval/mu_client.py --users N`.
The translation and tool-call scores came from a harness that is not part of this repo (its tool-call set is hand-built
and its translation sets are third-party); only the scores are included.

## Credits

- **Aaravomega** (Hugging Face) for the 2-bit IQ2_M file with an Indic importance matrix: https://huggingface.co/Aaravomega/sarvam-30b-GGUF-IQ2_M-IQ1_M
- **Sarvam AI** for Sarvam-30B and the official GGUF files (Apache-2.0): https://huggingface.co/sarvamai/sarvam-30b-gguf
- **sulabhkatiyar** (Hugging Face) for the EAGLE-3 draft head this work fine-tunes (Apache-2.0): https://huggingface.co/sulabhkatiyar/eagle3-sarvam-30b
- **llama.cpp** / ggml authors (MIT): https://github.com/ggml-org/llama.cpp

## License

Code: Apache-2.0 (`LICENSE`). The llama.cpp patches follow llama.cpp's MIT license. No model weights are included;
see `NOTICE`.
