#!/bin/bash
# Serve the chat-only build (101 of 128 experts per MoE layer, 128k of 262k output rows) with the EAGLE-3 draft head.
# Fits fully on a 16 GB GPU (peak ~15.1 GB). Extra args are passed to llama-server, e.g. --host 0.0.0.0.
# Foreground; Ctrl-C to stop. API: http://127.0.0.1:$PORT/v1/chat/completions
source "$(dirname "$0")/config.sh"
[ -f "$CHAT_GGUF" ] || { echo "missing $CHAT_GGUF (run: python3 prune/slice_gguf.py ...; see README)"; exit 1; }
[ -f "$DRAFT_GGUF" ] || { echo "missing $DRAFT_GGUF (draft head; see README)"; exit 1; }
exec "$SERVER_BIN" -m "$CHAT_GGUF" --port "$PORT" $BASE_ARGS $CHAT_ARGS "$@"
