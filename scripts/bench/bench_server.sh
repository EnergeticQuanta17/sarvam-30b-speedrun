#!/bin/bash
# Start llama-server, run the benchmark client against it, stop the server.
# Usage: scripts/bench/bench_server.sh MODEL TAG "SERVER_ARGS" [bench_server.py args...]
#   SERVER_ARGS are appended after the base args (-c 8192 -np 1 -fa on --jinja --seed 0 -t $THREADS --reasoning-budget 0).
#   Example: scripts/bench/bench_server.sh models/chat_only_k101_v128k.gguf chat "$CHAT_ARGS"
# Env: PORT, REPS (3), NPRED (256), ENVV ("VAR=val ..." for the server), SERVER_BIN, RESULTS_DIR.
# Output: $RESULTS_DIR/$TAG.json, $RESULTS_DIR/$TAG.vram (peak MiB), a line in $RESULTS_DIR/bench.csv,
#         server log in $LOG_DIR/server_$TAG.log.
# The default prompt set is the 7-prompt identity set (prompts.jsonl, 256 tokens each, ignore_eos).
# For the 112-prompt set with natural-length answers use:
#   NPRED=512 scripts/bench/bench_server.sh ... --prompts scripts/bench/speed112.jsonl --extra '{"ignore_eos": false}'
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../config.sh"; source "$HERE/../lib.sh"
M=$1; TAG=$2; EXTRA=$3; shift 3
REPS=${REPS:-3}; NPRED=${NPRED:-256}
mkdir -p "$RESULTS_DIR" "$LOG_DIR"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
[ "$used" -gt 1000 ] && die "GPU busy ($used MiB used); benchmark numbers need an idle GPU"
trap 'stop_server; [ -n "${VPID:-}" ] && kill $VPID 2>/dev/null' EXIT
start_server "$LOG_DIR/server_$TAG.log" "${ENVV:-}" -m "$M" $BASE_ARGS $EXTRA || exit 1
( peak=0; while kill -0 $SPID 2>/dev/null; do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    [ "$u" -gt "$peak" ] && { peak=$u; echo $peak > "$RESULTS_DIR/$TAG.vram"; }
    sleep 0.5; done ) &
VPID=$!
$PY "$HERE/bench_server.py" --url "http://127.0.0.1:$PORT" --out "$RESULTS_DIR/$TAG.json" --reps "$REPS" \
  --n-predict "$NPRED" --tag "$TAG" --warmup "$HERE/warmup_prompt.jsonl" "$@"
rc=$?
stop_server; kill $VPID 2>/dev/null; VPID=""
peak=$(cat "$RESULTS_DIR/$TAG.vram" 2>/dev/null || echo NA)
echo "[$TAG] peak VRAM ${peak} MiB"
if [ $rc = 0 ]; then
  $PY - "$RESULTS_DIR/$TAG.json" "$TAG" "$peak" "$EXTRA" "${ENVV:-}" "$M" >> "$RESULTS_DIR/bench.csv" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))["summary"]
print(",".join([sys.argv[2], f"{s['tg_mean']:.1f}", f"{s['tg_rep_stdev']:.1f}", f"{s['pp_all'][0]:.0f}", sys.argv[3],
      str(s['deterministic']), '"' + sys.argv[6].split('/')[-1] + '"', '"' + sys.argv[4] + '"', '"' + sys.argv[5] + '"']))
PY
fi
exit $rc
