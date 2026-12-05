#!/bin/bash
# Serve the 2-bit IQ2_M file (all 128 experts, full 262k vocabulary, 11.0 GB) with the EAGLE-3 draft head.
# Everything sits on the GPU (peak ~11 GB), which leaves ~5 GB for conversations: the full 131k context fits
# (add -c 131072), or many users (-np N -c N*1024; drop the draft head for more than one user, see README).
# Extra args are passed to llama-server. API: http://127.0.0.1:$PORT/v1/chat/completions
source "$(dirname "$0")/config.sh"
[ -f "$TWOBIT_GGUF" ] || { echo "missing $TWOBIT_GGUF (download: TWOBIT=1 SKIP_BENCH=1 scripts/reproduce.sh, or build it: scripts/make_2bit.sh)"; exit 1; }
[ -f "$DRAFT_GGUF" ] || { echo "missing $DRAFT_GGUF (draft head; see README)"; exit 1; }
exec "$SERVER_BIN" -m "$TWOBIT_GGUF" --port "$PORT" $BASE_ARGS $TWOBIT_ARGS "$@"
