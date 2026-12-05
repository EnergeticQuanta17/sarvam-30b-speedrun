#!/bin/bash
# End-to-end reproduction of the chat-only build:
#   1. check the machine   2. download the official Q4_K_M   3. clone llama.cpp at a956a852c, apply patches, build with CUDA
#   4. slice the chat-only GGUF (checks sha256)   5. fetch the draft head   6. benchmark (7 prompts x 256 tokens, 3 reps)
#   7. compare the output hashes with results/reference/chat_only_7prompt.json
# Every step is skipped when its output already exists, so the script can be re-run after a failure.
# Env: see scripts/config.sh. Extra: SKIP_CHECKS=1, SKIP_BENCH=1, BENCH112=1 (also run the 112-prompt benchmark),
#      TWOBIT=1 (also download the 2-bit IQ2_M file, 11 GB, and benchmark it; MAKE_2BIT=1 builds it from Sarvam's weights instead;
#      with BENCH112=1 on the 112-prompt set too),
#      JOBS (build parallelism).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/config.sh"; source "$HERE/lib.sh"
cd "$REPO"
mkdir -p "$MODELS_DIR" "$LOG_DIR" "$RESULTS_DIR"

# ---- 1. checks -------------------------------------------------------------------------------------------------
if [ "${SKIP_CHECKS:-0}" != 1 ]; then
  for c in git cmake curl python3 nvidia-smi sha256sum; do command -v $c >/dev/null || die "missing command: $c"; done
  [ -x "$NVCC" ] || command -v nvcc >/dev/null || die "CUDA toolkit (nvcc) not found; set NVCC=/path/to/nvcc"
  [ -x "$NVCC" ] || NVCC=$(command -v nvcc)
  vram=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  [ "$vram" -ge 15500 ] || die "GPU has ${vram} MiB; the chat-only build needs a 16 GB card (peak ~15.1 GB)"
  ram=$(awk '/MemTotal/ {print int($2/1048576)}' /proc/meminfo)
  [ "$ram" -ge 28 ] || say "WARNING: ${ram} GB RAM; ~32 GB is recommended (slicing and the nothing-cut config need it)"
  disk=$(df -BG --output=avail "$MODELS_DIR" | tail -1 | tr -dc 0-9)
  need=40; [ -f "$OFFICIAL_GGUF" ] && need=18; [ -f "$CHAT_GGUF" ] && need=1
  [ "$disk" -ge $need ] || die "only ${disk} GB free in $MODELS_DIR; need ~${need} GB (official 19.6 GB + chat-only 15.5 GB + build)"
  say "checks OK: GPU ${vram} MiB, RAM ${ram} GB, disk ${disk} GB free"
fi

# ---- 2. official model -----------------------------------------------------------------------------------------
if [ ! -f "$OFFICIAL_DIR/sarvam-30b-Q4_K_M.gguf-00006-of-00006.gguf" ]; then
  say "downloading $HF_MODEL_REPO (Q4_K_M, 6 shards, 19.6 GB) to $OFFICIAL_DIR"
  mkdir -p "$OFFICIAL_DIR"
  if command -v huggingface-cli >/dev/null; then
    huggingface-cli download "$HF_MODEL_REPO" --include "sarvam-30b-Q4_K_M.gguf-*" --local-dir "$OFFICIAL_DIR"
  else
    for i in 1 2 3 4 5 6; do
      f=sarvam-30b-Q4_K_M.gguf-0000$i-of-00006.gguf
      [ -f "$OFFICIAL_DIR/$f" ] && continue
      curl -fL --retry 5 -C - -o "$OFFICIAL_DIR/$f.part" "https://huggingface.co/$HF_MODEL_REPO/resolve/main/$f"
      mv "$OFFICIAL_DIR/$f.part" "$OFFICIAL_DIR/$f"
    done
  fi
fi

# ---- 3. patched llama.cpp --------------------------------------------------------------------------------------
if [ ! -x "$SERVER_BIN" ]; then
  if [ ! -d "$LLAMA_DIR/.git" ]; then
    say "cloning llama.cpp at $LLAMA_COMMIT"
    git clone "$LLAMA_REPO_URL" "$LLAMA_DIR"
    git -C "$LLAMA_DIR" checkout -q --detach "$LLAMA_COMMIT"
    PATCHES=("$REPO"/patches/000[1234]-*.diff)
    for p in "${PATCHES[@]}"; do say "apply $(basename "$p")"; git -C "$LLAMA_DIR" apply "$p"; done
  fi
  say "building llama-server (CUDA arch $CUDA_ARCH)"
  cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$NVCC" -DLLAMA_CURL=OFF -DLLAMA_BUILD_MTMD=OFF > "$LOG_DIR/cmake.log"
  cmake --build "$LLAMA_DIR/build" --target llama-server -j "${JOBS:-$(nproc)}" > "$LOG_DIR/build.log" 2>&1 \
    || { tail -20 "$LOG_DIR/build.log"; die "build failed (log: $LOG_DIR/build.log)"; }
  "$SERVER_BIN" --version 2>&1 | head -2
fi

# ---- 4. chat-only GGUF -----------------------------------------------------------------------------------------
if [ ! -f "$CHAT_GGUF" ]; then
  say "slicing the chat-only GGUF (byte copy, ~1 min)"
  $PY -c "import numpy, yaml, tqdm, requests" 2>/dev/null || die "python packages missing: pip install -r requirements.txt"
  $PY "$REPO/prune/slice_gguf.py" --gguf-py "$LLAMA_DIR/gguf-py" --in "$OFFICIAL_GGUF" --out "$CHAT_GGUF" --check-sha \
    || say "WARNING: sha256 differs from the published file (see message above); continuing"
fi

# ---- 5. draft head ---------------------------------------------------------------------------------------------
if [ ! -f "$DRAFT_GGUF" ]; then
  [ -n "$DRAFT_HEAD_URL" ] || die "draft head not found at $DRAFT_GGUF and DRAFT_HEAD_URL is not set (see README, 'Draft head')"
  say "downloading draft head"
  curl -fL --retry 5 -o "$DRAFT_GGUF.part" "$DRAFT_HEAD_URL" && mv "$DRAFT_GGUF.part" "$DRAFT_GGUF"
fi
if [ -n "$DRAFT_SHA256" ] && [ "$(sha256_of "$DRAFT_GGUF")" != "$DRAFT_SHA256" ]; then
  say "WARNING: draft head sha256 differs from the one used for the published numbers"
fi

# ---- 6. benchmark + 7. output check ----------------------------------------------------------------------------
[ "${SKIP_BENCH:-0}" = 1 ] && { say "done (benchmark skipped)"; exit 0; }
TAG=chat_only_7p
rm -f "$RESULTS_DIR/$TAG.json"
REPS=3 NPRED=256 bash "$HERE/bench/bench_server.sh" "$CHAT_GGUF" $TAG "$CHAT_ARGS"
$PY "$HERE/bench/check_reference.py" "$RESULTS_DIR/$TAG.json" "$REPO/results/reference/chat_only_7prompt.json" \
  && say "outputs match the reference" || say "WARNING: outputs differ from the reference (different GPU/driver/CUDA can change numerics)"
if [ "${BENCH112:-0}" = 1 ]; then
  REPS=3 NPRED=512 bash "$HERE/bench/bench_server.sh" "$CHAT_GGUF" chat_only_112p "$CHAT_ARGS" \
    --prompts "$HERE/bench/speed112.jsonl" --extra '{"ignore_eos": false}'
fi
if [ "${TWOBIT:-0}" = 1 ]; then
  if [ ! -f "$TWOBIT_GGUF" ]; then
    if [ "${MAKE_2BIT:-0}" = 1 ]; then bash "$HERE/make_2bit.sh"
    else
      say "downloading the 2-bit file from $TWOBIT_REPO (11.0 GB)"
      curl -fL --retry 5 -C - -o "$TWOBIT_GGUF.part" "https://huggingface.co/$TWOBIT_REPO/resolve/main/$TWOBIT_FILE" && mv "$TWOBIT_GGUF.part" "$TWOBIT_GGUF"
    fi
  fi
  [ "$(sha256_of "$TWOBIT_GGUF")" = "$TWOBIT_SHA256" ] || say "WARNING: 2-bit file sha256 differs from the one used for the published numbers"
  REPS=3 NPRED=256 bash "$HERE/bench/bench_server.sh" "$TWOBIT_GGUF" two_bit_7p "$TWOBIT_ARGS"
  if [ "${BENCH112:-0}" = 1 ]; then
    REPS=3 NPRED=512 bash "$HERE/bench/bench_server.sh" "$TWOBIT_GGUF" two_bit_112p "$TWOBIT_ARGS" \
      --prompts "$HERE/bench/speed112.jsonl" --extra '{"ignore_eos": false}'
  fi
fi
say "done. Results in $RESULTS_DIR (published numbers: README.md, results/)"
