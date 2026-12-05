# Source me. Every path and setting used by the scripts. Override any of them with environment variables.
# All paths default to locations inside the repo (models/, llama.cpp/, data/raw/, logs/ are git-ignored).
REPO=${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}

MODELS_DIR=${MODELS_DIR:-$REPO/models}
LLAMA_DIR=${LLAMA_DIR:-$REPO/llama.cpp}                        # patched llama.cpp checkout (scripts/reproduce.sh makes it)
SERVER_BIN=${SERVER_BIN:-$LLAMA_DIR/build/bin/llama-server}
DATA_DIR=${DATA_DIR:-$REPO/data/raw}                          # eval datasets (scripts/eval/fetch_data.py)
LOG_DIR=${LOG_DIR:-$REPO/logs}
RESULTS_DIR=${RESULTS_DIR:-$REPO/results/local}               # where new runs write (not committed by default)
PY=${PY:-python3}

# llama.cpp base commit the patches apply to
LLAMA_REPO_URL=${LLAMA_REPO_URL:-https://github.com/ggml-org/llama.cpp}
LLAMA_COMMIT=${LLAMA_COMMIT:-a956a852c}
CUDA_ARCH=${CUDA_ARCH:-120a-real}                             # RTX 50-series; use "native" or your GPU's arch otherwise
NVCC=${NVCC:-/usr/local/cuda/bin/nvcc}

# Official model: Sarvam AI, Apache-2.0, https://huggingface.co/sarvamai/sarvam-30b-gguf (6 shards, 19.6 GB)
HF_MODEL_REPO=${HF_MODEL_REPO:-sarvamai/sarvam-30b-gguf}
OFFICIAL_DIR=${OFFICIAL_DIR:-$MODELS_DIR/sarvam-30b-gguf}
OFFICIAL_GGUF=${OFFICIAL_GGUF:-$OFFICIAL_DIR/sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf}

# 2-bit build (the headline): IQ2_M of the whole model, all 128 experts, full vocabulary, 11.0 GB. Fits on a 16 GB card.
# Made by scripts/make_2bit.sh: llama-quantize IQ2_M from Sarvam's BF16 weights with the importance matrix below.
# The same file is hosted at https://huggingface.co/mpreetham/sarvam-30b-IQ2_M-GGUF (reproduce.sh downloads it).
TWOBIT_REPO=${TWOBIT_REPO:-mpreetham/sarvam-30b-IQ2_M-GGUF}
TWOBIT_FILE=${TWOBIT_FILE:-sarvam-30b-IQ2_M.gguf}
TWOBIT_GGUF=${TWOBIT_GGUF:-$MODELS_DIR/$TWOBIT_FILE}
TWOBIT_SHA256=5b79fabf4c5248c1f6ac4b827fcd677c8112da52cbd23b2d7e1de5f5e74f0b5d   # 11,045,052,960 bytes
IMATRIX_URL=${IMATRIX_URL:-https://github.com/EnergeticQuanta17/sarvam-30b-speedrun/releases/download/v1.0/imatrix_generic.gguf}
IMATRIX_GGUF=${IMATRIX_GGUF:-$MODELS_DIR/imatrix_generic.gguf}
IMATRIX_SHA256=eee04b3a8b459fffa8a8b0dd3b9e76b1816f02bd38fab34811634d0b529452c4   # 173,249,184 bytes

# Chat-only build: made by prune/slice_gguf.py from the official file
CHAT_GGUF=${CHAT_GGUF:-$MODELS_DIR/chat_only_k101_v128k.gguf}
CHAT_SHA256=ac6a5591683744d2a7b581c90b8953b2b076de9287f328d8a813a2530a5e3ee3

# EAGLE-3 draft head "A" (GGUF, pure Q4_K, 32k draft vocab), fine-tuned from sulabhkatiyar/eagle3-sarvam-30b.
# Hosted as an asset of this repo's v1.0 GitHub release.
DRAFT_HEAD_URL=${DRAFT_HEAD_URL:-https://github.com/EnergeticQuanta17/sarvam-30b-speedrun/releases/download/v1.0/eagle3_headA_v32_q4k.gguf}
DRAFT_GGUF=${DRAFT_GGUF:-$MODELS_DIR/eagle3_headA_v32_q4k.gguf}
DRAFT_SHA256=${DRAFT_SHA256:-e7b7b6b399110d67f6f364b0ecf3bdb875fa61afb69850a92b78eed8deae85ed}   # 196,335,328 bytes

# Server settings (identical to the measured runs)
PORT=${PORT:-18300}
THREADS=${THREADS:-16}
BASE_ARGS="-c 8192 -np 1 -fa on --jinja --seed 0 -t $THREADS --reasoning-budget 0"
E3_ARGS="--spec-type draft-eagle3 -md $DRAFT_GGUF -ngld 99 --spec-draft-n-max 1 --spec-draft-n-ubatch 64"
CHAT_ARGS="-ngl 99 -bs $E3_ARGS"
TWOBIT_ARGS="-ngl 99 -bs $E3_ARGS"                           # same engine and draft head as the chat-only build
# nothing cut: experts stay in pinned host RAM, a 12.5 GB GPU expert cache holds the hot ones
CACHE_MIB=${CACHE_MIB:-12500}
NOCUT_ARGS="-ngl 99 -cmoe -lm none --moe-cache-cpu-share 0 --moe-cache-mib $CACHE_MIB -bs $E3_ARGS"
