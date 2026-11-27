# Sarvam-30B speedrun

How fast can one person chat with [Sarvam-30B](https://huggingface.co/sarvamai/sarvam-30b-gguf) on a single
16 GB consumer GPU (RTX 5070 Ti)? This repo has everything needed to repeat the answer: a small patch stack for
llama.cpp, the lists that say which parts of the model to keep, a script that cuts the model file, and the benchmark.

The rule was: serve Sarvam AI's own Q4_K_M file and never re-compress it. Pieces of the file may be dropped, but
every weight that is kept is the original bytes. Two setups came out of this:

- **Nothing cut.** The official file as it is. Expert weights stay in host RAM and a GPU cache holds the busy ones.
  Patched llama.cpp plus an EAGLE-3 draft head that guesses the next token.
- **Chat-only build.** Keeps 101 of the 128 experts in each MoE layer and 131,072 of the 262,144 output-layer rows,
  so the whole model fits on the GPU. It is faster, but it loses coding ability (see the price list below).

Blog post: coming soon. Full research log: [docs/REPORT.md](docs/REPORT.md).

## Results

Single user, greedy decoding, reasoning off, llama-server, RTX 5070 Ti 16 GB. Generation speed (tokens per second).

| setup | model file | 7-prompt benchmark (256 tokens each, 3 reps) | 112-prompt benchmark (95 non-code prompts) | peak VRAM (MiB) |
|---|---|---:|---:|---:|
| start: stock llama.cpp, official file, GPU expert cache | official Q4_K_M (19.6 GB) | 229.5 | 234.0 | 15,523 |
| nothing cut: patches + expert cache + draft head | official Q4_K_M (19.6 GB) | 304.2 | 309.1 | 15,377 |
| chat-only build: patches + draft head, all on GPU | sliced (15.45 GB) | **420.0 ± 1.3** | **413.2** | 15,137 |

The blog quotes the 112-prompt benchmark (`scripts/bench/speed112.jsonl`: real user questions, FLORES translations,
English/Hindi chat, rewrites and 17 coding prompts; natural-length answers up to 512 tokens, 3 reps), averaged over the
95 non-code prompts. On the code prompts the chat-only build "runs" at 482 t/s because it mostly repeats itself, which the
draft head guesses easily; that is not real speed. Every step of the speedrun on this benchmark, with the all/non-code/code
splits: `results/speed_112prompt/summary_by_split.csv`.

- The chat-only number was reproduced from these patches on a clean llama.cpp checkout: 420.6 t/s, with output text
  identical to the original build (`results/speed_7prompt/clean_rebuild_check/`).
- The draft head changes speed only. The text is decided by the main model's own check of each guessed token.
- Fine print on "same text": the patched kernels round a little differently from stock llama.cpp, so on the full model
  the text differs from stock llama.cpp after some characters (`results/speed_7prompt/nothing_cut/text_vs_stock_bisect.txt`).
  Speculative decoding in llama.cpp is also not byte-identical to plain greedy decoding. Both are rounding effects, not
  pruning effects.
- More users: see `results/multi_user/multi_user.csv` (for example, the chat-only build without the draft head serves 1,622 t/s in total to 32 users).

## The price of the chat-only build

Same patched build and draft head, full model vs chat-only. Greedy, reasoning off.

| skill | test | full model | chat-only |
|---|---|---:|---:|
| code | HumanEval pass@1 (164) | 79.3% | **1.2%** |
| code | MBPP sanitized, lenient (257) | 72.4% | **3.9%** |
| translation | English → Hindi, chrF++ | 51.6–52.0 | 51.26 |
| translation | Hindi → English, chrF++ | 59.5 | 59.76 |
| tool calls | 200 prompts: parsed / right name / right arguments | 188–189 / 189 / 119 | 198 / 197 / 120 |
| maths | GSM8K test (1,319), first stated answer | 88.2% | **40.2%** |

The expert keep list was picked with chat, translation and tool-call calibration data. Code is what broke:
with all experts but the 128k rows HumanEval is 56.7%, and with 101 experts but all rows it is 3.0%.
So the expert cut does most of the damage. Use the nothing-cut setup if you need code.
Details: `results/quality/`, `docs/REPORT.md`.

## Requirements

- Linux, an NVIDIA GPU with 16 GB VRAM, a CUDA toolkit (nvcc) and driver, cmake, a C++ compiler, git, curl
- about 32 GB RAM (the nothing-cut setup keeps the expert weights, most of the 19.6 GB file, in pinned host memory)
- about 40 GB free disk (official file 19.6 GB + chat-only file 15.45 GB + build)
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

**Draft head:** `reproduce.sh` downloads the fine-tuned EAGLE-3 head from this repo's
[v1.0 release](https://github.com/EnergeticQuanta17/sarvam-30b-speedrun/releases/tag/v1.0) to
`models/eagle3_headA_v32_q4k.gguf` (sha256 `e7b7b6b399110d67f6f364b0ecf3bdb875fa61afb69850a92b78eed8deae85ed`).
How it was trained: `archive/train_draft/`.

## Run it

```
scripts/run_server_chat_only.sh       # chat-only build, all on GPU
scripts/run_server_nothing_cut.sh     # official file + GPU expert cache, nothing cut
```
Both serve an OpenAI-style API on `http://127.0.0.1:18300/v1/chat/completions` (`PORT` to change).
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

- **Sarvam AI** for Sarvam-30B and the official GGUF files (Apache-2.0): https://huggingface.co/sarvamai/sarvam-30b-gguf
- **sulabhkatiyar** (Hugging Face) for the EAGLE-3 draft head this work fine-tunes (Apache-2.0): https://huggingface.co/sulabhkatiyar/eagle3-sarvam-30b
- **llama.cpp** / ggml authors (MIT): https://github.com/ggml-org/llama.cpp

## License

Code: Apache-2.0 (`LICENSE`). The llama.cpp patches follow llama.cpp's MIT license. No model weights are included;
see `NOTICE`.
