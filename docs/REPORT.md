# Sarvam-30B speedrun: single-user decode tok/s in llama.cpp (RTX 5070 Ti 16 GB)

> Research log of the speedrun, copied from the working tree. File paths in it (`results/...`, `scripts/...`,
> `speedrun/...`, `llama.cpp-r4f`, patch names such as `r2c2_vs_upstream_full.diff`) refer to that working tree, not to this repo.
> In this repo: patches are in `patches/` (`r2c2_vs_upstream_full.diff` = `0001`, `r4f_b6_vs_r2c2.diff` = `0002`,
> `blogb_mu_fix.diff` = `0003`), the model slice is made by `prune/slice_gguf.py`, and the small result files are in `results/`.
> `r2b_k101_v131072.gguf` is the same file as `chat_only_k101_v128k.gguf` here. Blog post: coming soon.

Goal: maximum batch-1 (single-user) generation speed for Sarvam-30B; the author set a target of 500 t/s.

**Constraint set by the author (during round 1): the served model must be the official Q4_K_M quantization.** Allowed:
pruning/slicing those same bytes (experts, layers, lm_head vocab rows), any runtime flag, any code/kernel patch, any speculative
method (drafts may be any format). Not allowed: requantizing target tensors or serving community IQ2/Q2/Q3 files.

Machine: RTX 5070 Ti 16 GB (896 GB/s, sm_120), 24 threads, 30 GB RAM, PCIe 5.
Model: llama.cpp arch bailingmoe2, 19 layers (layer 0 dense, 1-18 MoE: 128 experts top-6 + 1 shared), hidden 4096,
64/4 heads, vocab 262,144. The untied lm_head (Q6_K, 881 MB) is 37% of the active bytes per token (840 of 2252 MiB, `results/phase1/active_bytes.txt`; 23% for the 128k-row slice)
but 24-27% of the time (it runs at ~95% of peak bandwidth, the other kernels less efficiently).
The official Q4_K_M file is 19.6 GB, so the unpruned model does not fit in VRAM.

How the work was run: a coordinator session ran one subagent per track, strictly one GPU job at a time (a `GPU_LOCK` file
passed the GPU between tracks). Every experiment has a dated line in `LOG.md`; each track has `results/<track>/SUMMARY.md`.

| round | track | topic | summary file |
|---|---|---|---|
| 1 | phase 1 | harness, baselines, runtime sweep, nsys profile | results/phase1/SUMMARY.md, profile.md |
| 1 | phase 2 | quantization mixes: **not run** (dropped by the Q4_K_M-only rule; its lm_head ideas moved to phase 3 / round 2 B) | - |
| 1 | phase 3 | speculative cost curve, n-gram, self-drafts, pruned targets | results/phase3/SUMMARY.md, verify_cost.csv |
| 1 | phase 4 | trained draft heads (EAGLE-3, DFlash family, MTP) | results/phase4/SUMMARY.md, research.md |
| 2 | track A | backend sampling with reasoning off, host overhead, EAGLE3 fine-tune | results/round2_A/SUMMARY.md |
| 2 | track B | full-GPU Q4_K_M slices: expert masks + lm_head vocab rows | results/round2_B/SUMMARY.md |
| 2 | track C | kernel fixes (fused MoE top-k), lossless hot-vocab decoding | results/round2_C/SUMMARY.md |
| 2 | track D | EAGLE3 live-vs-offline acceptance investigation | results/round2_D/SUMMARY.md |
| 3 | track E | better EAGLE3 head on deployment-like data: **incomplete** (data generated, not trained) | this file, section 14 |
| 3 | track F | expert-matvec / attention fusion / async decode: **stopped** at code reading | this file, section 15 |
| 4 | track E (resumed) | EAGLE3 head fine-tuned on the served model's own outputs: **head A, +2.2%** | this file, section 16; LOG.md |
| 4 | track F (resumed) | host-side / sampler / draft-graph work in `llama.cpp-r4f`: **+4.8%, 7/7 identical** | this file, section 17; LOG.md |

## FINAL RESULT (round 4, 2026-11-23): 420 t/s

**Headline: 420.0 t/s** (420.0 +- 1.3, reps 418.6 / 421.1 / 420.2, and a repeat row 420.3 +- 1.5; `results/round4_F/combo`, job 53, J2 protocol)
= **1.83x** the 229.5 start. Same model file as the 391.5 headline (`r2b_k101_v131072.gguf`: k101 expert slice + 128k vocab rows, official Q4_K_M bytes),
two changes on top:

| config (same session, job 53) | t/s | vs r2c2 + stock head |
|---|---:|---:|
| r2c2 + stock EAGLE3 head (the 391.5 config) | 393.3 (start) / 393.7 (end) | 1.00 |
| r2c2 + retrained head A (section 16) | 402.6 | +2.4% |
| r4f build (section 17) + stock head | 412.2 | +4.8% |
| **r4f build + head A** | **420.0 / 420.3** | **+6.8%** |

- Per category at 420: en 412, hi 395, translate 393, code 484, rewrite 449 (acceptance .59 / .51 / .50 / .83 / .75).
- **Lossless with respect to the 391.5 build:** r4f + head A gives 7/7 byte-identical text to r2c2 + stock head and to r2c2 + head A (`combo/identity.txt`).
  The draft head only decides which tokens get proposed; the target's verify decides the text. (EAGLE3 vs non-spec greedy remains 0/7, as before.)
- **Quality, scored on the r4f binary + head A** (`scripts/r4f/job_quality_head.sh`, job 54): en->hi 51.26, hi->en 59.76, tools 198/197/120, identical to the
  391.5 build's scores (expected, given identical text on the harness; scored anyway).
- A second run (job 57, during a heavy disk copy, noisier) gave 419.2 / 416.5 for r4f + A against 392.6 for the control.
- Reproduction from patches: `patches/r2c2_vs_upstream_full.diff` then `patches/r4f_b6_vs_r2c2.diff` (see Verification 2026-11-24 for the clean-rebuild check).
  `patches/r4f_wip_add_rmsnorm_UNTESTED.diff` is an unfinished add+rms_norm fusion that is in the `llama.cpp-r4f` source tree but NOT in the 420 binary.

Best command (from project root):
```
speedrun/llama.cpp-r4f/build/bin/llama-server -m speedrun/models/r2b_k101_v131072.gguf -ngl 99 -c 8192 -np 1 -fa on \
  --jinja -t 16 --reasoning-budget 0 -bs --spec-type draft-eagle3 -md speedrun/models/eagle3/r4e_A_v32_q4p.gguf \
  -ngld 99 --spec-draft-n-max 1 --spec-draft-n-ubatch 64
```

## Previous final result (rounds 1-3, 2026-11-19 to 2026-11-21; re-measured 2026-11-21)

All configs serve the **official Q4_K_M bytes** (pruning/slicing only). Harness: 7 prompts x 256 tokens, greedy, RTX 5070 Ti 16 GB.
**Headline: 391.5 t/s** (3 reps in one session 386.7 / 394.3 / 393.6, `results/verify/J2`; independent confirmations: 393.9 from a clean
rebuild's control run, `verify/J3`, and 391.1 from the fresh-server protocol, `verify/J4`) vs the **229.5 t/s** start measured in this
harness (`results/phase1/bench.csv`) = **1.71x**. Speculation is EAGLE3 only; the 441 t/s n-gram figure is retired (see below).

| step | config | t/s as first measured | re-measured (J2, 3 reps, one session) | x vs 229.5 (re-measured if available) |
|---|---|---:|---:|---:|
| start | official Q4_K_M, GPU expert cache (13000 MiB), mmap | 229.5 +- 1.4 (phase 1) | not re-run | 1.00 |
| round 1 | + `-lm none` (pinned host experts) | 248.9 | **248.5** (248.1-248.8; 249.1 re-run at session end) | 1.08 |
| round 1 | + EAGLE3 head (sulabhkatiyar, 48k draft vocab, patched llama.cpp), cache 12500 | 277.4 | not re-run | 1.21 |
| round 2 B | k101 expert prune (dx masks) + lm_head sliced to 128k rows, full GPU, + EAGLE3 (r2b, no `-bs`) | 350.2 | not re-run | 1.53 |
| round 2 A | + backend sampling with thinking off (think-prefill fix), 32k draft vocab (r2) | 373.0 | not re-run | 1.63 |
| round 2 C | + fused top-k MoE routing kernel for non-power-of-2 expert counts, rms_norm/q8_1 fusion (r2c2) | 393.8 | **391.5** (386.7-394.3) | **1.71** |

The same ladder without speculation (all re-measured in J2): slice + `-bs`, r2 build 318.8 (315.2-320.6); + fused kernels (r2c2) 344.9 (344.6-345.1).
(The first-measured 307.7 for the slice was the r2b build without `-bs`; it was not re-run. 318.8 equals the 318.8 of round 2 C and 320.3 of round 2 A.)

Measurement notes:
- All J2 rows are 3 reps in one session with a fresh server per row, deterministic text across reps; the spread is rep-to-rep (stdev 0.2-4.2 t/s).
  Full table: `results/verify/J2/SUMMARY.md`; GPU temp/clock/power at the start and end of each row: `gpu_state.log`.
- Session drift check: stock 249 measured first (248.5) and last (249.1) in the same session.
- Other rows re-measured in J2: 351 (hot-vocab 128k + EAGLE3) = 352.1 (m6) / 350.6 (m8); 322 (hot 96k = 98304 rows, m8, no draft) = 319.8 (316.2-321.6);
  307.7 -> 318.8 (see above, different build flags); **292 -> 278.8** (see the 292 note below).
- Byte-identity of the lossless hot-vocab rows reconfirmed: 322 and 351 (m6 and m8) are 7/7 identical to a fresh full-vocab reference on the same build and to the
  historical round 2 C references (`verify/J2/identity.txt`). EAGLE3 (394) vs non-spec (345) is 0/7 identical, as documented under Losslessness.
- Clean rebuild (`verify/J3`): the r2c2 source rebuilt from `patches/` on a fresh upstream worktree runs 392.2 (388.1-394.4) vs a 393.9 control (same session) with
  identical outputs; the re-sliced `r2b_k101_v131072.gguf` is sha256-identical to the original (`ac6a5591...3ee3`) and the sliced file is a byte slice of the official Q4_K_M.

**The 441 t/s result is a harness artifact and is retired as a headline.** `bench_server.py` warmed up on `en_chat_1`, the first benchmark prompt, so the
ngram-mod pool had already seen that prompt's output when timing began, and the pool keeps learning across reps. Re-measured under the old protocol the same config gives
486 +- 52 t/s (reps 440 / 475 / 543, non-deterministic; `verify/J2`). Under a fair protocol (`verify/J4`: fresh server per rep, held-out warmup prompt
`scripts/verify/warmup_prompt.jsonl`, one pass over the 7 prompts):

| config | rep means | mean | en / hi / translate / code / rewrite |
|---|---|---:|---|
| EAGLE3 alone (headline config) | 385.9, 393.6, 393.8 | 391.1 | 380 / 363 / 358 / 466 / 428 |
| EAGLE3 + ngram-mod 8/4/16 | 396.8, 396.5, 396.3 | 396.5 (+1.4%) | 360 / 356 / 342 / 576 / 425 |

So n-gram speculation is not a general speed-up: it is worth ~+24% on code (576 vs 466), neutral on rewrite (425 vs 428), and 2-5% *slower* on fresh English / Hindi chat and
translation (the extra n-gram drafts rarely hit and add verify work). Offer it as an option for code and edit-heavy workloads. The earlier copy-heavy numbers (530-870, 517-533 in
round 1) were measured before this fix (rep 0, pool primed by the warmup) and were not re-measured under the fair protocol.

Per category at the headline (J2): en 382, hi 363, translate 358, code 465, rewrite 428.

Quality of the final build (r2c2 + EAGLE3, k101 + 128k rows; `scripts/r2b/quality.sh`, `verify/J4/quality/SUMMARY.txt`, single greedy runs, 200 items) vs full Q4_K_M:

| config | en->hi chrF++ | hi->en | tool calls parsed/name/args |
|---|---:|---:|---|
| full Q4_K_M (cache config) | 51.6-52.0 | 59.5 | 188-189 / 189 / 119 |
| final build, EAGLE3 | 51.26 | 59.76 | 198 / 197 / 120 |
| final build, EAGLE3 + ngram-mod | 51.36 | 59.82 | 197 / 196 / 118 |
| (r2b build, no spec, round 2 B) | 50.75 | 59.86 | 199 / 198 / 119 |

Differences of ~0.5 chrF++ are inside the ~2 point CI of 200 items. This scores the build that is benchmarked; earlier reports scored the r2b build.
**Byte-identical-to-full-vocab option:** lossless hot-vocab decoding (round2_C) = 351 t/s with EAGLE3 (re-measured 350.6-352.1), 322 without (re-measured 319.8).

Best command (from project root):
```
speedrun/llama.cpp-r2c2/build/bin/llama-server -m speedrun/models/r2b_k101_v131072.gguf -ngl 99 -c 8192 -np 1 -fa on \
  --jinja -t 16 --reasoning-budget 0 -bs --spec-type draft-eagle3 -md speedrun/models/eagle3/sulabh_v32g_q4p.gguf \
  -ngld 99 --spec-draft-n-max 1 --spec-draft-n-ubatch 64
# optional, for code / edit-heavy workloads (396.5 fair, 576 on code, but slower on chat):
#   --spec-type draft-eagle3,ngram-mod --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16
```

## Timeline and incidents

- **2026-11-19 01:50:** round 1 started. An earlier llama-server (port 8085) had already exited, so the GPU was free.
- **02:19:** the coordinating Claude Code process exited (cause not recorded). Phase 1 stopped mid-sweep, and the GPU sat idle until about 10:20, when the author returned. Phase 1 was resumed and finished.
- **~10:30:** the author asked for speculative decoding first. They then set the Q4_K_M-only rule and asked for EAGLE-3/DFlash-style methods to be tried. Phase 3 and phase 4 ran.
- **11:32:** phase 4 was cut off by an API usage limit. The GPU was then taken by another project (a Qwen llama-server). Round 1 was written up on CPU only, and `GPU_FREE` was written at 15:12.
- **2026-11-20 19:20:** round 2 started (the author set a `/goal` asking for a breakthrough). Tracks B -> A -> C -> D ran in sequence.
  - A and C were cut off by a usage limit at about 20:25 and resumed at 22:12.
  - Subagents were blocked by the harness from writing their own SUMMARY.md files for C and D. The coordinator saved their reports verbatim.
- **2026-11-21 00:10:** round 3 (tracks E and F) was running when the author asked to wrap up if the gains had plateaued.
  - F was stopped, since it was still at the code-reading stage.
  - E was time-boxed, then cut off by a usage limit at about 00:25, after generating its training data.
  - E was not resumed: the author had asked to wrap up, and a robotics job was then sharing the GPU.
  - `GPU_FREE` was written at 03:20.
- **2026-11-21 (afternoon/evening):** verification pass (J1-J4, `results/verify/`): headline re-measure, clean rebuild from patches, fair n-gram protocol. See "Verification (2026-11-21)".
- **2026-11-22 23:00 to 2026-11-23 02:15:** round 4 (tracks E and F resumed as background agents on a local GPU job queue). E trained head A (+2.2%) and started sweeps; F reached 411.9 (b6).
  Both agents were killed at ~02:15 by a usage limit before writing summaries; the coordinator reconstructed this from `LOG.md` and the result folders.
- **2026-11-23 evening:** combined run r4f + head A = 420.0 (job 53), quality scored on that binary (job 54), sweep heads D/E (jobs 55, 57; not better than A).

## Round 1 TL;DR (superseded by the table above)

| workload | best config | t/s | VRAM | quality | lossless? |
|---|---|---:|---:|---|---|
| chat / Hindi / translation / code generation (official Q4_K_M) | expert cache + `-lm none` + **EAGLE3 head n_max 1** (patched build) | **277** (en 281, hi 268, tr 268, code 290, rw 285) | 15.5 GB | = Q4_K_M | yes up to verify numerics (see Losslessness) |
| same, stock build, no draft | `-cmoe -lm none --moe-cache-mib 13000 --moe-cache-cpu-share 0` | 249 | 15.6 GB | en->hi chrF++ 52.0, hi->en 59.5, tools 188/200 | yes (reference) |
| code / rewrite generation | EAGLE3 n_max 2 | 297 / 308 | 15.5 GB | = Q4_K_M | as above |
| copy-heavy edits (rewrite a file / letter in full) | stock build + `--spec-type ngram-simple,ngram-mod` (8/4/16) | **517-533** code edit, 416-514 Hindi edit | 15.6 GB | 52.2, tools 190/190/122 (unchanged) | as above |
| best lossy, Q4_K_M bytes pruned | k72 expert-pruned + lm_head cut to 48k rows (`models/k72_v48k.gguf`, full GPU), stock build | 345 (no spec); 408/351/377/472/338 with ngram (en/hi/tr/code/rw) | 10.8 GB | en->hi 48.3, tools 176/172/67 | no (pruned) |

**Verdict:**
- 500 t/s is reached only on copy-heavy output (edits, repeated requests).
- On free-form chat, the best lossless result is 277 t/s (+11% over 249).
- The best lossy (pruned) result is 345-472 t/s, depending on the category.

## Round 1 experiments (phases 1, 3, 4)

### 0. Baselines of other quantizations (phase 1, for reference only; not allowed as the final target)
| file | placement | t/s | VRAM MiB | note |
|---|---|---:|---:|---|
| official Q4_K_M | `--n-cpu-moe 5` | 153.3 | 15419 | the old project default |
| official Q4_K_M | `-cmoe --moe-cache-mib 13000` (mmap) | 229.5 | 15527 | the known best before the speedrun |
| Aaravomega IQ2_M (Indic imatrix) | full GPU | 321.3 | 10787 | 335 with `-bs`; llama-bench tg128 342 |
| Aaravomega IQ2_S | full GPU | 284.9 | 10425 | |
| Aaravomega IQ1_M | full GPU | 339.1 | 7959 | low quality |
| requant Q3_K_S (from Q4_K_M) | full GPU | 304.0 | 13875 | not scored |
| DevQuasar Q2_K | full GPU | 323.7 | 11949 | not scored. K-quants are as fast as IQ2_M despite more bytes, because IQ dequant is ALU-bound |

### 1. Runtime flags (phase 1, cache config unless noted)
- **`-lm none` (or mlock): +8% (229 -> 249), identical text.** This is the biggest free win.
- **`-bs` backend sampling: +2.8% cache, +4.0% IQ2_M, identical text.**
  - The catch: it is ignored when `--reasoning-budget` is set (common/sampling.cpp:428).
  - Without the budget, the model thinks despite enable_thinking=false.
  - So it needs a reasoning-off fix before it helps the deployment format.
- **No effect** (output identical):
  - `-t 8/12/16/24`, `--poll`, `-c 4096`, GRAPH_OPT=1.
  - Disabling CUDA graphs costs 1-2%; PDL=0 costs 2%.
- **Worse:**
  - KV q8_0: -3%.
  - `-fa off`: -15%, and runs out of memory at cache 13000.
  - cpu-share 0.1/0.25: -9% and nondeterministic.
  - `-ub 128`: changes 2/7 texts.

### 2. Placement / expert cache (phase 1)
| config | t/s | VRAM |
|---|---:|---:|
| `--n-cpu-moe 5` | 153 | 15.4 GB |
| cache 12500 (mmap) | 224 | 15.0 GB |
| cache 13000 (mmap) | 229.5 | 15.5 GB |
| **cache 13000 `-lm none`** | **248.9** | 15.6 GB |
| cache 13350, -c 4096, -ub 128 | 252 | at the VRAM limit, changes text |
| cache 13500 | does not fit | |

Hit rate ~98.4%; misses cost 12.9 MB/token over PCIe. Cache 12500 (needed to fit a draft head) costs ~1-2%.

### 3. Profile (nsys, phase 1)
- **Q4_K_M cache: 4.36 ms/token.**
  - lm_head (Q6_K, 881 MB) 24% at 95% of peak bandwidth.
  - routed experts 23.5% (~800 GB/s); attention + shared + dense 20%; H2D misses 5%; small ops 11.5%.
  - **GPU idle 16%:** the moe-cache callback syncs once per MoE layer (18x per token), and graphs split into 19 per token.
- **IQ2_M full GPU (reference): 3.18 ms/token.**
  - IQ expert dequant is ALU-bound (55% of bandwidth); lm_head 27%; GPU idle 10% (~200 us of server CPU per token).
- **Takeaways:**
  - The lm_head is the single largest item and is already bandwidth-bound: only fewer bytes help (vocab slicing).
  - Fixed overhead of ~0.65 ms/token bounds non-speculative gains.

### 4. Speculative cost curve (phase 3, verify_cost.csv)
Time to verify k tokens in one step (ms):

| target | k=1 | 2 | 3 | 4 | 6 | 8 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|
| Q4_K_M cache 13000 | 4.04 | 4.60 | 5.11 | 5.85 | 6.73 | 7.56 | 15.10 | 16.05 |
| k72 full GPU | 3.81 | 4.37 | 5.02 | 5.43 | 6.42 | 7.47 | 8.27 | 9.12 |

- **Verify is not free on this MoE:** 4 tokens cost 1.45x one token, 8 tokens 1.9x (each token touches other experts).
- On the cache config, 12+ tokens doubles the cost (cache thrash).
- **Draft budget for 500 t/s on Q4 cache:**
  - per-token acceptance 0.8 requires a draft costing <= 0.13 ms/token;
  - acceptance 0.9 allows <= 0.55 ms/token;
  - acceptance 0.7 cannot reach 500 even with a free draft.

### 5. N-gram speculation (phase 3, lossless target)
- ngram-simple default: neutral on chat; 438-447 t/s on edits.
- **ngram-simple + ngram-mod 8/4/16:**
  - neutral on chat and Hindi (272/249), +12% translation (278), -4% code;
  - **533 code edit, 416 Hindi edit**;
  - repeated identical requests 570-920 t/s.
- Short drafts (n3, n4 m8) and ngram-cache cost 2-27% on chat.
- The harness "rewrite" prompt is a polite rewrite, not a copy, so ngram acceptance there is only 0.1-0.3.

### 6. Self-drafts from Q4_K_M slices (phase 3)
- Layer-dropped / k28 / top-2 / 32k-lm_head drafts, built with p3_slim_gguf.py plus a 20-line d2t patch in llama.cpp-p3.
- **Result: garbage.** The 6-layer draft runs at 1038 t/s alone, but acceptance is 0.005 (93 t/s as a draft).
- Dropping only 3 middle layers of k72 already breaks the text.
- A full-depth draft reads >= 0.9 GB per token. **No training-free self-draft can pay off.**

### 7. Pruned Q4_K_M targets (phase 3, full GPU, lossy)
| target | t/s | +ngram best | VRAM | en->hi chrF++ | tools parsed/name/args |
|---|---:|---:|---:|---:|---|
| Q4_K_M reference | 249 | | 15.6 GB | 51.6 | 189/189/119 |
| deploy_hib_k72 (72/128 experts) | 268 | 465 (with repetition loops) | 11.5 GB | 48.3 | 176/172/94 |
| **k72 + lm_head 48k rows** | **345** | 449 | 10.8 GB | 48.3 | 176/172/67 |
| k72 + lm_head 32k rows | 353 | | 10.8 GB | 46.6 | 174/169/49 |
| k72 top-4 | 292 | | 11.5 GB | 45.7 | 157/154/67 |
| k72 + 32k rows + top-4 | 399 | | 10.7 GB | not scored | |

- Cutting lm_head rows is the strongest lossy lever (-0.85 ms/token).
- **Its cost is tool-argument copying:** rare tokens cannot be emitted.

### 8. Trained draft heads (phase 4)
- **EAGLE-3**
  - llama.cpp's eagle3 needs the target to expose layer inputs. bailingmoe2 did not, so an 8-line patch went into the worktree speedrun/llama.cpp-eagle3; the graph is unchanged without a draft.
  - A second patch skips the FFN and lm_head on the draft's KV-only verify pass (+1%).
  - HF head `sulabhkatiyar/eagle3-sarvam-30b` (SpecForge, 116M tokens, vLLM MAL 3.31):
    - converted with a custom converter (tokenizer copied from the target, q/k permuted, d2t absolute);
    - lm_head sliced 262k -> 48k frequency-ranked rows (coverage 0.92-1.00), pure Q4_K, 233 MB;
    - tap layers [1, 10, 19] in llama.cpp convention.
  - `adarshxs` v2 head: acceptance <= 0.06, unusable.

  | EAGLE3 config (cache 12500) | t/s | en | hi | tr | code | rw | accept/draft token |
  |---|---:|---:|---:|---:|---:|---:|---|
  | n_max 1 (3 reps) | **277.4** | 281 | 268 | 268 | 290 | 285 | 0.46-0.70 |
  | n_max 2 (3 reps) | 275.7 | 279 | 259 | 252 | 297 | 308 | 0.33-0.58 |
  | n3 / n4 / n4 p0.5 / n6 p0.7 (1 rep) | 251 / 232 / 267 / 271 | | | | | | |
  | Q8_0 80k head, n4 | 194 | | | | | | same acceptance |

  - Mean accepted length is ~1.8-2.1 on chat and ~2.7 on code.
  - Per cycle: target verify of 3 tokens 5.3 ms (its Q6_K lm_head alone 1.04 ms), plus draft 1.2 ms (0.33 ms per draft token).
  - **Draft quantization matters, acceptance does not change:** Q8_0 -> Q4_K took n4 from 194 to 232.
- **MTP:** impossible. The checkpoint has no NextN layers.
- **DFlash / DFlash2 / DSpark / LiliCorr:** no Sarvam checkpoints exist. Training one needs 100M+ tokens on multi-GPU, which is infeasible here.
- **Self-distillation fine-tune:** the tools exist (feature capture, TTT trainer, token generator, 2790 prompts).
  - Only 71 samples were generated before the run was cut off (rate limit, then the GPU went to another project).
  - Nothing was trained in round 1. Round 2 track A trained one; see section 10.

## Round 2 experiments (tracks A-D)

### 9. Full-GPU Q4_K_M slices (track B): the single biggest lever
Thesis: if the Q4_K_M bytes fit fully in VRAM, the expert-cache syncs disappear and the whole token runs as CUDA graphs. Slicing
lm_head rows also cuts the largest single per-token read. All slices are byte copies of the official tensors
(`scripts/p3_slim_gguf.py`). Token ids do not change: sliced logits are scattered back into the 262,144-wide vector, and every
other id gets -inf.

**9a. Expert masks.** Round 1's masks (mass_hib / deploy_hib) destroyed hi->en at k101/k87 (27-29 chrF). New `dx_k*` masks add the
translate-to-English calibration (chatcal_xxen_hi) to the deployment mixture. Masks were scored on the full model with
`LLAMA_EXPERT_MASK`, which is exactly equivalent to slicing.

| mask | en->hi | hi->en | tools parsed/name/args |
|---|---:|---:|---|
| full Q4_K_M | 51.6-52.0 | 59.5 | 188-189/189/119 |
| dx_k110 | 51.03 | 58.73 | 195/195/119 |
| dx_k104 | 51.06 | 58.74 | 197/196/121 |
| **dx_k101** | 51.32 | 60.51 | 198/197/120 |
| dx_k94 | 51.27 | 59.02 | 194/193/113 |
| dx_k87 | 51.09 | **29.72** (cliff) | 188/187/106 |
| old mass_hib_k101 / deploy_hib_k87 | 38.6 / 50.1 | 27.4 / 28.8 | 180/-/63 ; 170/-/101 |

- **Finding:** on full GPU, speed does not depend on the expert count. k101 with the full vocab already fits (15.3 GB); the vocab size sets the speed.

**9b. Vocab ranking** (`scripts/r2b/vocab.py`):
- Forced in first: 197 control tokens and 256 byte-fallback tokens.
- Then ranked by weighted counts: target greedy outputs x8 (gen.bin plus 1,448 new generations = 519k tokens on non-eval prompts), project corpora x1, and Wikipedia/Sangraha for the long tail.
- Held-out token coverage: 64k rows 0.985, 96k 0.996, 128k 0.9986.
- **Failure mode:** tool arguments. Their values are rare tokens without the leading-space marker. Adding word-boundary "twins" or prompt tokens covers only ~40% of the misses, so that idea was dropped.

**9c. Frontier (k101, full GPU):**

| config | VRAM MiB | t/s | en->hi | hi->en | tool args |
|---|---:|---:|---:|---:|---:|
| k101 full vocab | 15279 | 266.7 | 51.32 | 60.51 | 120 |
| **k101 + 128k rows** | 14859 | **307.7** | 50.75 | 59.86 | 119 |
| k101 + 96k rows | 14755 | 320.2 | 50.89 | 59.02 | 105 (rejected) |
| k101 + 64k rows | 14649 | 335.0 | 50.96 | 54.19 | 75 (rejected) |
| k101 full + EAGLE3 n1 | 15649 | 316.7 | = k101 | | slightly over the VRAM budget |
| k101 128k + EAGLE3 n1 | 15231 | 350.2 | | | |
| k101 128k + EAGLE3 n2 / n3 p0.5 | 15231 | 342.1 / 324.7 | | | longer drafts lose |
| k101 128k + EAGLE3 n1 + ngram-mod | 15245 | 387.6 (rep 0, warmup-primed; see FINAL RESULT) | 51.43 | 60.39 | 115 |

### 10. Backend sampling with reasoning off, and host overhead (track A)
- **Problem:** `-bs` (backend sampling: argmax on GPU, no 262k-logit copy to host) gives +3-5% with identical output. But `--reasoning-budget` silently disables it (common/sampling.cpp:428), and without the budget Sarvam writes reasoning even with enable_thinking=false.
- **Fix** (`r2a_think_prefill.patch`):
  - With enable_thinking=false, the empty `<think></think>` block is appended to the prompt and also fed to the output parser as if it had been generated. The reasoning-budget sampler is then dropped, and `-bs` stays on.
  - The two block tokens are decoded one per batch. **Failure along the way:** the first version prefilled them in a batch, which left 0/7 outputs identical (batched-prefill numerics flip near-ties).
- **Results:**

  | target / config | before | after | change | check |
  |---|---:|---:|---:|---|
  | Q4_K_M cache 12500 | 247.1 | 255.6 | +3.4% | 7/7 exact (prefix) |
  | k101 v128k, no draft | 305.4 | 320.3 | +4.9% | 7/7 exact (prefix) |
  | k101 v128k + EAGLE3 n1 (48k head) | 334.3 | 371.3 | +11.1% | spec numerics |
  | Q4_K_M cache + EAGLE3 n1 / n2 (48k-row draft head) | 277.3 | 288.1 / 291.7 (n2 with the 32k head re-measured at 278.8, see Verification) | +4-5% | spec numerics |

  - **Why spec gains more:** acceptance for English rose 0.48 -> 0.56. Without `-bs`, the reasoning-budget sampler sat in the chain.
- **Host overhead:** server ms/token minus llama-bench fell from ~207 us to ~55 us.
  - perf shows 97% of host samples spinning in cudaStreamSynchronize; llama, ggml and server code together are under 1.5%.
  - The remaining gap is the sync/launch bubble between tokens. It needs async decode (not done).
- **Failed:** pinned host memory for the MoE-cache slot maps and the expert-id readback (`r2a_moe_pinned.patch`): 247.3 vs 247.1, no gain, because driver sync latency dominates.
- **32k draft vocab** for the EAGLE3 head, ranked on target outputs: 373.0 vs 371.3 (+0.5%). Kept as `models/eagle3/sulabh_v32g_q4p.gguf`.
- **EAGLE3 + ngram-mod** through one `--spec-type` list: 420 t/s (rep 0).
- **Failed: EAGLE3 fine-tune** on gen2 (1,391 target sequences, 394k feature rows, 9.7 GB capture, 3000 steps TTT4).
  - Held-out step-0 accuracy went 0.718 -> 0.768, but live speed fell: 357 t/s (48k) and 360.5 (32k) vs 371-373. Step-0-only TTT1 was neutral (371).
  - Two trainer bugs fixed along the way: out-of-draft-vocab targets caused a CUDA assert, and the response-start offsets were wrong.

### 11. Kernel fix: fused MoE top-k for non-power-of-2 expert counts (track C)
- **Problem:** upstream's fused top-k MoE routing kernel only handled power-of-2 expert counts. Pruned models (101 experts) silently fell back to ~8 kernels per layer: argsort alone took 131 us/token.
- **Fix:**
  - added the counts 72/87/94/101/104/110;
  - fixed per-thread sizing for counts not divisible by 32;
  - made the normalization bit-identical to the unfused chain. **Failure along the way:** before that, 0/7 outputs matched.
- **Result:** 302.9 -> 329.0 t/s (+8.6%) in isolation, 7/7 identical. Kernel launches per token went from ~530-600 to ~380 (track C's nsys; the 380 was not recomputed).
- **Fused rms_norm x mul writing q8_1**, reused by the next matvec (38 fewer launches): ~+1%, within noise, 7/7 identical. Kept.
- **Stacked on track A's build:**

  | config | r2 | r2c2 |
  |---|---:|---:|
  | k101 v128k | 318.8 | 345.2 |
  | k101 v128k + EAGLE3 n1 | 370.5 | **393.8** |
  | k101 full vocab + EAGLE3 n1 | 329.4 | 345.1 |
  | + ngram-mod (rep 0, warmup-primed; retired, see FINAL RESULT) | 420 | 441.3 |

- This bug affects every expert-pruned MoE in llama.cpp, so it is a good upstream PR candidate.

### 12. Lossless hot-vocab decoding (track C, new technique)
- **How it works:**
  - At load, the lm_head rows of the full-vocab model are permuted hot-first in VRAM (a byte copy, no new GGUF).
  - Decoding uses only the first N rows. Tokens wait in a per-slot server queue.
  - Every m tokens, one batched matvec checks the cold rows against the stored hidden states.
  - On a miss, the KV cache, prompt, sampler and EAGLE3 state roll back, and that position is re-decoded with all rows.
- **Result:** output is byte-identical to the full vocab.

  | config | t/s | check |
  |---|---:|---|
  | full vocab, no draft | 275.5 | ref |
  | hot 96k, m8, no draft | **321.8** (+17%; beats the lossy 128k slice's 318.8; J2 re-measure 319.8) | 7/7 identical |
  | hot 128k, m8 + EAGLE3 | 350.6 (vs 345.1 full vocab; J2 re-measure 350.6) | 7/7; 200/200 tool calls identical, args 119 |
  | hot 128k, m6 + EAGLE3 (1 rep) | 351.8 (J2: 352.1, 3 reps) | 7/7 |
  | hot vocab + EAGLE3 + ngram-mod | worse than the full-vocab ngram run (rep-0 values 374 vs 425; 3-rep means 385.7 vs an inflated 599.6, so only the direction is meaningful) | **worse**, 6/7 |

- **Why the gain is small with spec:**
  - each cold check costs ~0.62 ms;
  - each rollback discards ~m/2 tokens (about 1% of tokens roll back at 128k);
  - spec decoding already has fewer verify steps per token.
- **Bug found:** `process_token()` overwrote the next input token, which broke delayed emission. Fixed.

### 13. EAGLE3 acceptance investigation (track D)
- **Hypothesis (from track A):** the stock head scores 0.72 offline but ~0.5 live, so the llama.cpp integration must be wrong. **Result: the hypothesis was false.**
- **Method:**
  - A PyTorch bf16 reference of the head (`scripts/r2d/e3_ref.py`).
  - `LLAMA_E3_DUMP` in llama.cpp-r2d2 dumps live features, draft inputs and outputs, and accepts.
  - The reference recomputes the drafts on exactly the live features.
- **Live vs reference:** argmax agreement 0.91-0.98 at steps 0-2. Live acceptance is 0-3 points below the bf16 reference (near-tie flips from the Q4_K head and the target's Q4_K embedding).
- **Suspects ruled out:**
  - Taps: [1,10,19] is best at 0.611, ahead of [2,11,19] 0.590, [1,10,18] 0.484 and [0,9,18] 0.442.
  - Embedding: the target's vs the head's own makes no difference (0.7464 vs 0.7459).
  - Also consistent: rope, q/k permutation, norm order, positions, KV after rejection, d2t.
- **Real cause of the gap:** the data. The same head scores 0.746 on the gen2 mix (gsm8k 0.85) but 0.563 on harness-like chat. Drafted positions are also harder, because they follow misses.
- **Draft vocab:** the full 262k vocab gets only 0.583 vs 0.563 with the 32k slice, so the slice is not the problem.
- **Draft-length sweep (failed to beat n1):**

  | config | t/s |
  |---|---:|
  | n1 | 393.9 |
  | n5 p0.6 | 385.2 |
  | n4 p0.6 / n4 p0.5 | 383.0 / 377.6 |
  | n3 p0.4 | 377.3 (code 550, others worse) |
  | n2 p0.5 / n3 p0.5 / n2 p0.4 | 372.3 / 363.1 / 361.0 |

  - An offline policy simulation predicted +3% for p_min-gated longer drafts. It did not happen.
- **Failed: `LLAMA_E3_MERGE=1`**, which decodes a verify batch's draft KV rows together with the next seed token. It gave 394.8 (+0.2%, noise) and breaks n_max > 1 (acceptance about 0). It is off by default.

## Round 3 (incomplete at wrap-up)

### 14. Track E: deployment-matched EAGLE3 head
- **Done:**
  - Built a 2,212-prompt deployment-like set (en/hi/hinglish/kn/ta chat, translation, code, rewriting). The harness prompts were strictly held out.
  - Generated the target's greedy responses with the r2b k101 v128k server: **818k tokens, 0 errors**. Files: `results/round3_E/gen3.bin`, `.ids`, `prompts.jsonl`, plus harness replay tokens in `harness.bin`.
- **Not done:** feature capture, the KL-regularized fine-tune, offline screening with e3_ref.py, conversion and benchmarking. The run was cut off by a usage limit, and the author then asked to wrap up.

### 15. Track F: kernels and async decode
- Stopped at the code-reading stage. The only output is `results/round3_F/r2c2_vs_upstream.diff`: the complete diff of the best build against upstream llama.cpp.

### 16. Round 4 track E: EAGLE3 head trained on the served model's own outputs
- Data: gen3 (818k tokens, round 3) = the served config's greedy replies to 2,212 deployment-like prompts (harness prompts held out). Features captured at taps 1/10/19
  on the k101 v128k target, stored fp8 (format check: harness step-0..3 bf16 0.605/0.541/0.524/0.501 = fp8 0.604/0.542/0.523/0.499).
- **Head A**: from the sulabh head, lr 2e-5 cosine, KL(stock||new) 0.3, TTT4, 2000 steps (~15 min on the 5070 Ti). Offline held-out step-0..3
  0.551/0.501/0.480/0.464 -> 0.585/0.545/0.525/0.509; harness replay step-0 0.605 -> 0.629.
- Live (r2c2, job 42): **402.3 vs 393.7 (+2.2%)**, acceptance en .55 -> .59, hi .47 -> .51, translate .44 -> .50, code .83, rewrite .75 -> .76. Unlike round 2's fine-tune
  (offline +5 points, live -3 to -4%), this one transfers: the training text is what the served model actually writes on deployment-like prompts.
- n2 p0.5 is still slower than n1 with head A (382.8 vs 402.3; stock n2 369.8): acceptance did not reach the ~0.65-0.7 where longer drafts pay.
- Heads B (lr 1e-4, KL 0.1), C (lr 5e-5, KL 0), D/E (gen3 + gen4 = 1.93M tokens, 4000 steps, lr 5e-5 / 1e-4): harness step-0 0.614-0.616, all below A (0.629).
  Live on r4f (job 57, noisy): D 402.4 +- 13.5, E 415.0, A 419.2 / 416.5. More data did not help. Head A is kept.

### 17. Round 4 track F: the host side of a speculative step (`llama.cpp-r4f`)
Profile first (nsys, `results/round4_F/prof/`): one EAGLE3 step (~1.56 tokens) was 4-6 graph launches, ~21 small blocking input uploads and ~70 syncs; the GPU sat idle
~350 us per token (12% of wall). Host CPU work is <3%; the rest is driver round trips. Changes, each benchmarked against same-session r2c2 controls (b1-b6), all 7/7 identical:

| change | result |
|---|---|
| greedy fast path: target sampler chain = [logit_bias] + greedy on the GPU | first SLOWER (b1 330.7 no-spec vs 345.7): upstream argmax runs one CUDA block per 262k-row; fixed with a multi-block argmax (128 parts x 256 threads, first-max ties) |
| ...and a draft-side greedy | broke drafting (acceptance 0, 165.6 t/s): the draft chain returned no candidates; removed (draft keeps top-k 10) |
| don't copy the logits row to the host for sample-only chains | the hidden cost: a greedy-only chain still shipped the full 262k logits row (1 MB) to the host and filled a 262k CPU candidate array. Fixed in two steps (b2 -> b4); E3 377 -> **402.4** |
| EAGLE3 merge (decode the verify batch's draft KV row with the next seed token) + fused fc (E3 encoder inside the merged draft graph) | 4 graph launches per step instead of 6: **408.8** |
| async graph-input uploads (one sync per split instead of one blocking copy per input) | v1 no gain (still synced per copy); v2 **410.5** |
| skip the logits ggml_pad copy when every sampler chain has a row; all of the above default-on | **411.9** (b6), repeat 410.5; pad skip worth ~0.5% |
| vector FA kernel for the 2-token verify (`LLAMA_R4F_FA_VEC2`) | slower (361 vs 377); off |

Remaining gap: ~254 us of host/driver gaps per step (48 syncs, 22 memcpy calls). The add+rms_norm fusion was started and not finished (untested diff saved).

## What worked and what did not (all rounds)

| idea | round / track | result | kept? |
|---|---|---|---|
| `-lm none` (pinned host experts for the expert cache) | 1 / p1 | +8%, identical | yes (cache config) |
| expert cache sized to the VRAM limit (13000-13350 MiB) | 1 / p1 | 249-252 | superseded by full-GPU slices |
| threads, `--poll`, `-c 4096`, GRAPH_OPT, smaller ubatch | 1 / p1 | no gain | no |
| KV q8_0, `-fa off`, cpu-share > 0 | 1 / p1 | -3%, -15%, -9% (some nondeterministic) | no |
| EAGLE3 head fine-tuned on the served model's own replies (head A) | 4 / E | +2.2-2.4%, text unchanged | **yes** |
| more training data / other LRs for the head (B-E) | 4 / E | no better than A | no |
| greedy sampler fast path + multi-block argmax + no host logits copy | 4 / F | +2.4% (E3 393 -> 402) | **yes** |
| EAGLE3 merge + fused fc + async inputs + pad-copy skip | 4 / F | +2.4% more (402 -> 412) | **yes** |
| vector FA kernel for 2-token verify | 4 / F | -4% | no |
| n-gram speculation (ngram-simple + ngram-mod) | 1 / p3 | 2x on copy-heavy edits (rep 0, not re-measured), neutral on chat | yes, as an add-on |
| ngram-cache, ngram-map-k/k4v, short ngram drafts | 1 / p3 | -2 to -27% on chat | no |
| self-drafts from Q4_K_M slices (dropped layers, k28, top-2, 32k lm_head) | 1 / p3 | acceptance 0.005, garbage text | no |
| k72 pruning + 48k-row lm_head | 1 / p3 | 345 t/s but tool args 67/119 | superseded by k101 + 128k |
| top-4 experts (override-kv), on k72 | 1 / p3 | 292 t/s (291.6), en->hi 45.7 | no |
| EAGLE3 head (sulabhkatiyar) + bailingmoe2 patch | 1 / p4 | +11% | yes |
| EAGLE3 adarshxs v2 head | 1 / p4 | acceptance <= 0.06 | no |
| MTP / DFlash / DFlash2 / DSpark / LiliCorr | 1 / p4 | no checkpoint; training infeasible on one GPU | no |
| Q8_0 draft head | 1 / p4 | slower than Q4_K, same acceptance | no |
| dx_k101 expert masks (with xxen calibration) | 2 / B | quality = full model | yes |
| lm_head 128k rows | 2 / B | +15%, within ~1 chrF | yes |
| lm_head 96k / 64k rows | 2 / B | faster, but tool args 105 / 75 | no |
| vocab "twins" for tool arguments | 2 / B | covers only ~40% of misses | no |
| think-prefill so `-bs` works with reasoning off | 2 / A | +3.4 to +11% | yes |
| pinned MoE-cache slot maps | 2 / A | 0% | no |
| 32k target-ranked draft vocab | 2 / A | +0.5% | yes |
| EAGLE3 fine-tune on gen2 | 2 / A | -3 to -4% live despite better offline accuracy | no |
| eagle3 + ngram-mod combined | 2 / A, C, J4 | the +12% (441) was a harness artifact; fair protocol: +1.4% overall (396.5 vs 391.1), code +24%, chat -2 to -5% | yes, as an option for code / edit-heavy use |
| fused top-k MoE kernel for non-power-of-2 expert counts | 2 / C | +8.6%, identical | yes |
| fused rms_norm x mul -> q8_1 reuse | 2 / C | ~+1% (noise) | yes |
| lossless hot-vocab decoding | 2 / C | +17% without spec, +2% with EAGLE3, worse with ngram | yes, as the byte-identical option |
| hunt for an EAGLE3 integration bug | 2 / D | no bug: integration matches the reference | - |
| longer drafts n2-n5 with p_min | 1 / p4, 2 / D | all below n1 on chat | no |
| `LLAMA_E3_MERGE` | 2 / D | +0.2%, breaks n>1 | no |
| deployment-matched head fine-tune | 3 / E | data generated, never trained | open |
| expert matvec / attention fusion, async decode | 3 / F | not attempted | open |

**Why 500 t/s on chat was not reached:**
- At 391.5 t/s the step costs about 2.55 ms per emitted token. The non-spec target is 344.9 t/s (2.90 ms), against a 2.14 ms byte floor (466 t/s) for the k101 + 128k slice.
- Speculation is capped by the head's live acceptance (accepted / drafted tokens, n1, recomputed from `results/round2_C/e_v128k_k.json`):
  en 0.55, hi 0.47, translate 0.44, code 0.84, rewrite 0.75. (The earlier 0.49 translate / 0.81 code values came from the offline reference replay, not the live run.)
- Verify cost also grows with draft length on this MoE: 4 tokens cost 1.45x one token, 8 tokens 1.87x.
- N-gram speculation does not fix this on chat (fair protocol: 360 en / 356 hi / 342 translate, below EAGLE3 alone); it only helps code (576) and copy-heavy edits.
- Reaching 500 needs roughly 0.7+ acceptance on chat, or another ~0.5 ms per token removed from the target step.

## Losslessness (all rounds)
- **Identical greedy text (7/7)** for these non-speculative changes:
  - `-lm none`, threads, poll, -c, CUDA graphs/PDL;
  - `-bs` with think-prefill (the old output is an exact prefix of the new one, which is 2 tokens longer because the think block now sits in the prompt);
  - the fused top-k kernel and the rms_norm/q8_1 fusion;
  - lossless hot-vocab decoding vs the full vocab (7/7, and 200/200 tool calls).
- **Speculative decoding (ngram, EAGLE3) is not bitwise identical to non-spec greedy** (0-1/7 prompts).
  - Cause: batched verify kernels flip near-tie argmaxes. The same effect appears with `-ub 128` and with batched prefill.
  - Accept/reject is exact greedy against the target's own verify logits.
  - Measured quality is unchanged: round 1 en->hi 51.6 -> 52.2, tools 189 -> 190; final r2c2 build with EAGLE3 51.26 / 59.76 / 120, with ngram 51.36 / 59.82 / 118 (J4).
- **Pruned and sliced targets are lossy, but measured:** k101 + 128k scores en->hi 50.75 vs 51.6-52.0, hi->en 59.86 vs 59.5, and tool args 119 vs 119 (r2b, no spec); the final build with EAGLE3 scores 51.26 / 59.76 / 120.

## Reproduction (from the project root)

Builds:
- `speedrun/llama.cpp-r2c2`: the best build. The complete diff against upstream a956a852c is `patches/r2c2_vs_upstream_full.diff` (see `patches/README.md`).
  It includes `tools/eagle3-capture/`, which is missing from the older `results/round3_F/r2c2_vs_upstream.diff` and from the chain below although both change
  `tools/CMakeLists.txt` to add it; the configure fails without it (copy `patches/eagle3-capture/` into `tools/` when using the chain).
- The chain of patches:
  - `results/round2_A/r2a_full_vs_upstream.patch`: EAGLE3 support, d2t lm_head slice, expert mask, think-prefill, pinned memory.
  - `results/round2_C/r2c_vs_r2.patch`: fused top-k, rms_norm/q8_1 fusion, hot-vocab decoding.
  - `results/round2_D/r2d_vs_r2c2.patch`: E3 dump and merge, both optional.
  - Copies of all of these are in `patches/`.
- Build: `cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DLLAMA_CURL=OFF -DLLAMA_BUILD_MTMD=OFF`,
  then `cmake --build build --target llama-server -j20`. The explicit nvcc path is required (`/usr/bin/nvcc` fails CUDA compiler detection).
- Reproducibility (J3): a build from a fresh upstream worktree + patches gives 392.2 t/s vs 393.9 for the original build, with identical outputs.
- The llama.cpp working copies and model files are not in git (see `.gitignore`).

Models:
- Target: `p3_slim_gguf.py --in <official Q4_K_M> --layers 0,...,18 --keep results/round2_B/masks/dx_k101.keep --vocab-rows 131072 --vocab-freq results/round2_B/vocab_rank.json --out speedrun/models/r2b_k101_v131072.gguf`
  - Use `--vocab-rows 0` for the full-vocab file used by hot-vocab decoding (`speedrun/models/r2b_k101_v0.gguf`, 15.9 GB; deleted after verification to save disk,
    regenerable in about 1 minute: `p3_slim_gguf.py --in <official Q4_K_M> --layers 0,...,18 --keep results/round2_B/masks/dx_k101.keep --vocab-rows 0 --out speedrun/models/r2b_k101_v0.gguf`).
  - Re-slicing the 128k file from the official Q4_K_M gives a sha256-identical file (J3).
- EAGLE3 head:
  - Download `sulabhkatiyar/eagle3-sarvam-30b`.
  - Run `scripts/phase4/convert_eagle3.py` with the 32k vocab from `scripts/phase4/build_vocab2.py`.
  - Then `llama-quantize --pure Q4_K`, producing `speedrun/models/eagle3/sulabh_v32g_q4p.gguf`.

Commands (`B` = `-ngl 99 -c 8192 -np 1 -fa on --jinja -t 16 --reasoning-budget 0 -bs`, `E` = `--spec-type draft-eagle3 -md speedrun/models/eagle3/sulabh_v32g_q4p.gguf -ngld 99 --spec-draft-n-max 1 --spec-draft-n-ubatch 64`):

| result | command |
|---|---|
| **391.5 t/s (394 first measured)** | `speedrun/llama.cpp-r2c2/build/bin/llama-server -m speedrun/models/r2b_k101_v131072.gguf B E` |
| 396.5 t/s fair protocol (441 retired; 576 on code) | same, with `--spec-type draft-eagle3,ngram-mod --spec-ngram-mod-n-match 8 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16` |
| 351 t/s (re-measured 352.1 / 350.6), byte-identical to full vocab | `LLAMA_LM_HOT=$PWD/speedrun/results/round2_C/vocab_perm.i32 LLAMA_LM_HOT_N=131072 LLAMA_LM_COLD_M=6 speedrun/llama.cpp-r2c2/build/bin/llama-server -m speedrun/models/r2b_k101_v0.gguf B E` |
| 322 t/s (re-measured 319.8), byte-identical, no draft | same env with `LLAMA_LM_HOT_N=98304 LLAMA_LM_COLD_M=8`, without E |
| 292 t/s (original, 48k head) / 278.8 (re-measured, 32k head), unpruned official file | `speedrun/llama.cpp-r2/build/bin/llama-server -m models/sarvam-30b-gguf/sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf -ngl 99 -cmoe -lm none --moe-cache-mib 12500 --moe-cache-cpu-share 0 -bs --spec-type draft-eagle3 -md <HEAD> -ngld 99 --spec-draft-n-max 2 --spec-draft-n-ubatch 64`; original `<HEAD>` = `speedrun/models/eagle3/sulabh_L1-10-19_v48k_q4p.gguf`, re-measure used `sulabh_v32g_q4p.gguf` |
| 249 t/s, stock llama.cpp | `llama.cpp/build/bin/llama-server -m <official Q4_K_M> -ngl 99 -cmoe -lm none --moe-cache-mib 13000 --moe-cache-cpu-share 0 -c 8192 -np 1 -fa on --jinja -t 16 --reasoning-budget 0` |

Benchmark and checks:
- Benchmark: `RESDIR=... speedrun/scripts/bench_server.sh MODEL TAG "ARGS" [--warmup speedrun/scripts/verify/warmup_prompt.jsonl]` (7 prompts x 256 tokens, greedy, ignore_eos, 3 reps).
  Always pass `--warmup` with a held-out prompt when n-gram speculation is on: the default warmup replays the first benchmark prompt, which primes the ngram-mod pool (the 441 artifact).
  For n-gram runs also use a fresh server per rep (`REPS=1`), because the pool learns across reps (J4 protocol: `scripts/verify/j4_fair_ngram_quality.sh`).
- Output comparison: `speedrun/scripts/compare_outputs.py`.
- Quality: `speedrun/scripts/r2b/quality.sh` (stage5 en->hi, hi->en, 200 tool calls).

## Next steps toward 500 t/s on chat (by expected value; updated 2026-11-23)
Done in round 4: the deployment-matched head (+2.2%, item 1 of the old list) and part of the host-side work (+4.8%). Acceptance with head A
(.59 en / .51 hi / .50 translate) is still below the ~0.65-0.7 where longer drafts pay, so n2/n3 still lose.
1. **Remaining host/driver gaps:** ~254 us per spec step (48 syncs, 22 memcpy). Keeping the sampled token on the GPU and launching the next step before syncing is worth up to ~7%.
2. **Expert matvec at ~80% of peak** (1.14 ms/token): gate+up fusion and sm_120 launch tuning. Attention-block fusions: QKV + QK-norm + rope + KV write, and the residual+norm chains.
3. **Per-request draft length:** n3 p0.4 gives code 550 t/s but hurts chat. Pick n_max by detected content type.
4. **Upstream PRs:**
   - the fused top-k MoE fix for non-power-of-2 expert counts;
   - the reasoning-budget / backend-sampling interaction;
   - the bailingmoe2 EAGLE3 layer taps.

## Verification (2026-11-21)

A CPU-and-GPU consolidation pass before the write-up, all under `results/verify/` (scripts in `scripts/verify/`).
- **J1** (`verify/J1/SUMMARY.md`): re-scoring of the expert-mask hi->en contradiction for Blog A: with the same recipe, k72 / k80 stay at 23-30 hi->en, while k87 (xxen weight 6) and k94-k101 score 57.6-61.4. The k101 mask used here (dx_k101) re-scored 60.84 hi->en, tools 199/197/123.
- **J2** (`verify/J2/SUMMARY.md`, `identity.txt`): 3-rep re-measure of every headline config in one session. Headline 391.5 (386.7-394.3). 249 -> 248.5 / 249.1 (start and end of session),
  307.7 -> 318.8 (build flags differ, see FINAL RESULT), 322 -> 319.8, 345 -> 344.9, 351 -> 352.1 (m6) / 350.6 (m8), 292 -> 278.8, 441 -> 486 +- 52 (old protocol, non-deterministic). Byte-identity of the hot-vocab rows 7/7.
- **J3** (`verify/J3/SUMMARY.md`, `CPU_RESULTS.md`): clean upstream rebuild from the patches: 392.2 vs 393.9 control, identical outputs; re-slice from the official Q4_K_M is sha256-identical.
  Found the `tools/eagle3-capture` gap and the nvcc flag (fixed in `patches/`).
- **J4** (`verify/J4/FAIR_SUMMARY.md`, `quality/SUMMARY.txt`): fair n-gram protocol (EAGLE3 391.1 vs EAGLE3 + ngram 396.5) and final-build quality (en->hi 51.26, hi->en 59.76, tools 198/197/120).
- **J5** (2026-11-24, job 64; `verify/J5/summary.txt`, `identity.txt`): clean rebuild of the 420 build (upstream a956a852c + `patches/r2c2_vs_upstream_full.diff` + `patches/r4f_b6_vs_r2c2.diff`, in `llama.cpp-r4f-repro/`), with head A: **420.6** (419.7/420.8/421.3) vs the original r4f binary 419.6 (start) / 421.2 (end); outputs 7/7 identical. The 420 headline reproduces from the published patches.

**The 292 discrepancy.** The original 291.7 (`results/round2_A/bench.csv` `a1_e3n2_all`, r2 build, cache 12500, `-bs`, EAGLE3 n2) used the **48k-row draft head**
(`sulabh_L1-10-19_v48k_q4p.gguf`). The reproduction command in this report elided the `-md` argument, and the J2 re-measure used the 32k head (`sulabh_v32g_q4p.gguf`), which is the head of
every later headline run. Acceptance at n2 differs accordingly (en 0.38 vs 0.45, hi 0.31 vs 0.37, code 0.47 vs 0.60; `verify/J2/s292_r2_unpruned_e3n2.out` vs `round2_A/a1_e3n2_all.json`), and speed with it
(en 272 vs 294, code 297 vs 327), while the n1 runs of the two heads agree (287.4 vs 288.1). So the gap (291.7 vs 278.8, -4.4%) is largely explained by the draft head at n2.
Not tested: the 48k head at n2 in the J2 session (no GPU use in this pass), so how much of the gap is session drift is unknown. Use 278.8 for the 32k-head config; 291.7 stands only for the 48k head and was not re-measured.
Neither number is a headline (the unpruned cache config is superseded by the full-GPU slice).
