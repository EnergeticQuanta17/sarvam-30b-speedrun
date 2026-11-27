# prune/: what the chat-only build keeps

| file | contents |
|---|---|
| `experts_keep_k101.txt` | Experts kept in each MoE layer. One line per layer (layers 1-18; layer 0 is dense): `<layer> <kept expert ids...>`, 101 of 128 ids per line. |
| `output_rows_128k.txt` | The 131,072 output-layer (lm_head) rows kept, one token id per line, ascending. |
| `vocab_order.i32` | All 262,144 token ids, most useful first (int32, little-endian). `output_rows_128k.txt` is the first 131,072 of these, sorted. Also the permutation for lossless hot-vocab decoding (`LLAMA_LM_HOT`, see `patches/README.md`). |
| `slice_gguf.py` | Builds the chat-only GGUF from the official Q4_K_M by copying byte ranges. No requantization. |

## Build the file

```
python3 prune/slice_gguf.py --gguf-py llama.cpp/gguf-py \
  --in models/sarvam-30b-gguf/sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf \
  --out models/chat_only_k101_v128k.gguf --check-sha
```
About 1 minute and 15.45 GB. Expected sha256: `ac6a5591683744d2a7b581c90b8953b2b076de9287f328d8a813a2530a5e3ee3`.
This was checked: the script, run with llama.cpp's gguf-py at `a956a852c`, gives that exact hash.
With a different `gguf` package version the file should still work, but the header layout and so the hash may differ.

`--no-keep` keeps all 128 experts and `--no-rows` keeps the full output layer, so other variants can be built too
(for example all experts + 128k rows). The sliced output layer needs the patched llama.cpp (it reads the `d2t` tensor).

## How the lists were chosen
- **Experts:** for each layer, rank experts by how much routing weight they get on a calibration mix (Hindi and English
  chat, tool calls, Hindi-to-English translation) and keep the top 101. Scored with `LLAMA_EXPERT_MASK` before slicing:
  the cliff is between 94 and 87 experts (Hindi-to-English collapses at 87). Code was not protected and does not survive (see the main README).
- **Output rows:** first all special/control tokens and the 256 byte-fallback tokens, then tokens by weighted frequency in
  the model's own greedy answers (weight 8) and in calibration corpora (weight 1, plus Wikipedia/Sangraha counts at 25% of
  the mass), then the rest by token id. 128k rows cover 99.86% of tokens in held-out model answers.
  The ranking script is in `archive/vocab_selection/` (it needs the original calibration data, which is not included).
Details: `docs/REPORT.md` (round 2, track B).
