#!/bin/bash
# Make the 2-bit IQ2_M file the blog measured (all 128 experts, full vocabulary, 11.0 GB) from Sarvam's official weights:
#   1. download sarvamai/sarvam-30b (fp32 on Hugging Face, 128.6 GB) shard by shard and rewrite it as bf16 (lossless, ~64 GB)
#   2. convert to one BF16 GGUF with llama.cpp's convert_hf_to_gguf.py (64.3 GB), then delete the safetensors
#   3. download the importance matrix from this repo's v1.0 release (llama-imatrix over ~1 MB of English, code,
#      maths and tool-call text; no Indic text)
#   4. llama-quantize --imatrix ... IQ2_M, and check the sha256 against the file behind the published numbers
# Peak disk ~135 GB during step 1-2 (64 GB bf16 safetensors + 64 GB GGUF), ~75 GB after. Every step is skipped when its
# output exists. Needs the llama.cpp checkout from scripts/reproduce.sh and: pip install torch safetensors huggingface_hub
# plus llama.cpp's own requirements for convert_hf_to_gguf.py (llama.cpp/requirements/requirements-convert_hf_to_gguf.txt).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/config.sh"; source "$HERE/lib.sh"
cd "$REPO"; mkdir -p "$MODELS_DIR" "$LOG_DIR"
ST=$MODELS_DIR/sarvam-30b-bf16; BF16=$MODELS_DIR/sarvam-30b-BF16.gguf
[ -f "$TWOBIT_GGUF" ] && { say "have $TWOBIT_GGUF"; exit 0; }
[ -f "$LLAMA_DIR/convert_hf_to_gguf.py" ] || die "llama.cpp checkout not found at $LLAMA_DIR (run scripts/reproduce.sh first)"
if [ ! -f "$BF16" ]; then
  say "1. downloading sarvamai/sarvam-30b and rewriting it as bf16 into $ST"
  $PY "$HERE/make_2bit/fetch_bf16.py" "$ST"
  say "2. converting to $BF16"
  rm -rf "$ST/_dl"
  $PY "$LLAMA_DIR/convert_hf_to_gguf.py" "$ST" --outtype bf16 --outfile "$BF16.part" > "$LOG_DIR/convert_bf16.log" 2>&1 \
    || { tail -20 "$LOG_DIR/convert_bf16.log"; die "conversion failed (log: $LOG_DIR/convert_bf16.log)"; }
  mv "$BF16.part" "$BF16"; rm -f "$ST"/model-*.safetensors
fi
if [ ! -f "$IMATRIX_GGUF" ]; then
  say "3. downloading the importance matrix"
  curl -fL --retry 5 -o "$IMATRIX_GGUF.part" "$IMATRIX_URL" && mv "$IMATRIX_GGUF.part" "$IMATRIX_GGUF"
fi
[ "$(sha256_of "$IMATRIX_GGUF")" = "$IMATRIX_SHA256" ] || say "WARNING: importance matrix sha256 differs from the published one"
QUANT=$LLAMA_DIR/build/bin/llama-quantize
if [ ! -x "$QUANT" ]; then
  say "building llama-quantize"
  cmake --build "$LLAMA_DIR/build" --target llama-quantize -j "${JOBS:-$(nproc)}" > "$LOG_DIR/build_quantize.log" 2>&1 \
    || { tail -20 "$LOG_DIR/build_quantize.log"; die "build failed"; }
fi
say "4. quantizing to IQ2_M (CPU, ~5 min on 12 cores)"
"$QUANT" --imatrix "$IMATRIX_GGUF" "$BF16" "$TWOBIT_GGUF.part" IQ2_M "$THREADS" > "$LOG_DIR/quantize_iq2m.log" 2>&1 \
  || { tail -20 "$LOG_DIR/quantize_iq2m.log"; die "quantize failed (log: $LOG_DIR/quantize_iq2m.log)"; }
mv "$TWOBIT_GGUF.part" "$TWOBIT_GGUF"
if [ "$(sha256_of "$TWOBIT_GGUF")" = "$TWOBIT_SHA256" ]; then say "sha256 matches the published file"
else say "WARNING: sha256 differs from the file behind the published numbers (a different llama.cpp commit can change it)"; fi
say "done: $TWOBIT_GGUF. You can delete $BF16 (64 GB) now."
