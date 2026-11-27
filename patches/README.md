# llama.cpp patches

Base: upstream llama.cpp commit `a956a852c` (`a956a852c9c8bc1fb07206364838ddef299178c0`, "Fix ctz64 on 32bit (#32273)", on `master`).
Apply in order. All four apply cleanly with `git apply` on a fresh checkout of that commit.

| # | file | what it does |
|---|---|---|
| 1 | `0001-eagle3-moe-kernels-hot-vocab.diff` | EAGLE-3 draft support for the `bailingmoe2` arch, sliced output layer with a `d2t` row-to-token map, expert mask, think-block prefill (keeps GPU sampling on with reasoning off), pinned host memory for the expert cache, fused top-k MoE routing for non-power-of-2 expert counts (101 experts), fused rms_norm + q8_1, lossless hot-vocab decoding, and the `tools/eagle3-capture` feature-capture tool used to train the draft head. |
| 2 | `0002-r4f-sampler-draft-graph-host.diff` | Host-side and sampler work ("r4f"): greedy fast path on the GPU with a multi-block argmax over the 262k vocab, no logits copy to the host for sample-only chains, the EAGLE-3 draft step merged with the next verify (4 graph launches per step instead of 6), the draft encoder (norm + fc) fused into the merged graph, async graph-input uploads, skip of the logits padding copy. Text output is unchanged (7/7 identical to the build without it). |
| 3 | `0003-server-multi-user-prompt-fix.diff` | llama-server fix: with several users, a new request's prompt tail was held back while other slots were generating, so users were served one at a time. Only affects `-np` > 1. |
| 4 | `0004-add-rms-norm-fusion.diff` | Residual-add + rms_norm + mul fusion. No measurable speed change, identical text (see the note below); included because every 112-prompt, multi-user and quality number was measured with it. |

## Environment variables added

None of these is needed for the published configs; all defaults are the tested behaviour.

| variable | patch | default | meaning |
|---|---|---|---|
| `LLAMA_EXPERT_MASK=<file>` | 1 | unset | Mask experts at load time from a keep file (`<layer> <kept ids...>` per line). Equivalent to slicing them out, without making a new file. Per-layer counts may differ. |
| `LLAMA_LM_HOT=<file>` | 1 | unset | Lossless hot-vocab decoding: int32 permutation of the 262,144 output rows (most frequent first), e.g. `prune/vocab_order.i32`. Only for the full output layer (not with a sliced file). |
| `LLAMA_LM_HOT_N=<n>` | 1 | 65536 | Number of hot rows computed every step. |
| `LLAMA_LM_COLD_M=<m>` | 1 | 8 | Check the cold rows every m tokens; roll back if a cold token would have won. |
| `LLAMA_LM_COLD_LOG=<file>` | 1 | unset | Debug log of cold checks. |
| `LLAMA_THINK_PREFILL=0` | 1 | on | Disable the empty think-block prefill. |
| `LLAMA_PROMPT_TAIL_SINGLE=<n>` | 1 | 2 | Last n prompt tokens are decoded one at a time (same KV numerics as generated tokens). |
| `LLAMA_MOE_PINNED=0` | 1 | on | Disable pinned host memory in the expert cache. |
| `GGML_CUDA_NO_TOPK_PRUNED=1` | 1 | off | Disable the fused top-k kernel for pruned expert counts. |
| `GGML_CUDA_NO_NORM_Q8=1` | 1 | off | Disable the fused rms_norm + q8_1 kernel. |
| `LLAMA_R4F_NO_GREEDY_FAST=1` | 2 | off | Disable the GPU greedy fast path. |
| `LLAMA_R4F_NO_FAST_ARGMAX=1` | 2 | off | Use the upstream one-block-per-row argmax. |
| `LLAMA_R4F_NO_DRAFT_GREEDY=1` | 2 | off | Draft uses the upstream top-k sampler instead of argmax. |
| `LLAMA_R4F_KEEP_RAW_SAMPLED_LOGITS=1` | 2 | off | Copy the logits row to the host even for sample-only chains. |
| `LLAMA_R4F_E3_MERGE=0` | 2 | on | Disable merging the draft step with the next verify. |
| `LLAMA_R4F_E3_FUSEFC=0` | 2 | on | Disable the fused draft encoder. |
| `LLAMA_R4F_ASYNC_INPUTS=0` | 2 | on | Blocking per-tensor input uploads (upstream behaviour). |
| `LLAMA_R4F_NO_PAD_SKIP=1` | 2 | off | Keep the logits padding copy. |
| `LLAMA_R4F_FA_VEC2=1` | 2 | off | Experimental: vector flash-attention kernel for 2-token batches. |
| `LLAMA_R4F_NO_ADD_NORM=1` | 4 | off | Disable the add + rms_norm fusion. |

## Apply and build

```
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout a956a852c
for p in ../patches/000[1234]-*.diff; do git apply "$p"; done
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DLLAMA_CURL=OFF -DLLAMA_BUILD_MTMD=OFF
cmake --build build --target llama-server -j
```
`120a-real` is the RTX 50-series (sm_120). For another GPU use its arch, or `native`.
On some systems `/usr/bin/nvcc` fails CMake's CUDA detection; pointing at `/usr/local/cuda/bin/nvcc` fixes it.
`scripts/reproduce.sh` does all of this.

## How the stack was checked
- Patches 1 + 2 on a clean checkout give a source tree identical to the build used for the 420 t/s headline.
  A binary rebuilt from them gave 420.6 t/s vs 419.6 / 421.2 for the original, with 7/7 identical outputs.
- Patches 1 + 2 + 3 + 4 give a source tree identical to the development tree used for the later
  multi-user, quality and 112-prompt runs.

## Note on patch 4
It was added after the 420 t/s (7-prompt) measurement, so that headline and the clean-rebuild check did not include it.
Every later run did (multi-user, quality, 112-prompt). Measured on its own by switching it off with `LLAMA_R4F_NO_ADD_NORM=1`
(112 prompts, 3 reps): chat-only 422.5 on vs 421.6 off, nothing cut 314.2 vs 314.3, and 7/7 identical text on both
(`results/speed_112prompt/patch0004_on_off.csv`). So it neither helps nor hurts; it is in the stack so the repo matches the numbers.
