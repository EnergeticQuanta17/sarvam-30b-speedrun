#!/bin/bash
# Serve the official, unmodified Q4_K_M file (all 128 experts, full vocab) with the EAGLE-3 draft head.
# The 19.6 GB model does not fit in 16 GB VRAM: all expert weights stay in pinned host RAM (-cmoe -lm none) and a
# GPU expert cache (CACHE_MIB, default 12500) keeps the most used experts on the GPU. Nothing is cut.
# Needs ~20 GB of free host RAM for the pinned experts. Extra args are passed to llama-server.
# Optional, also lossless: lossless hot-vocab decoding (see patches/README.md), e.g.
#   HOT_VOCAB=1 scripts/run_server_nothing_cut.sh   (LLAMA_LM_HOT=prune/vocab_order.i32 LLAMA_LM_HOT_N=131072 LLAMA_LM_COLD_M=6)
source "$(dirname "$0")/config.sh"
[ -f "$OFFICIAL_GGUF" ] || { echo "missing $OFFICIAL_GGUF (see README)"; exit 1; }
[ -f "$DRAFT_GGUF" ] || { echo "missing $DRAFT_GGUF (draft head; see README)"; exit 1; }
if [ "${HOT_VOCAB:-0}" = 1 ]; then
  export LLAMA_LM_HOT="$REPO/prune/vocab_order.i32" LLAMA_LM_HOT_N=${LLAMA_LM_HOT_N:-131072} LLAMA_LM_COLD_M=${LLAMA_LM_COLD_M:-6}
fi
exec "$SERVER_BIN" -m "$OFFICIAL_GGUF" --port "$PORT" $BASE_ARGS $NOCUT_ARGS "$@"
