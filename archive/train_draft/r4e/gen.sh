#!/bin/bash
# Round 4 E: generate gen4 target sequences with the served config (r2c2, r2b k101 v128k, -bs, stock EAGLE3 n1; greedy), resumable,
# then capture + compact them into feat_r4e/g4_* shards (fp8 g, tail 384).
set -u
cd /path/to/project
SRD=speedrun; R=$SRD/results/round4_E; L=$SRD/logs/r4e; F=$SRD/feat_r4e; PY=.venv/bin/python; mkdir -p $L
if ! grep -q "^done" $L/gen4.log 2>/dev/null; then
  $SRD/llama.cpp-r2c2/build/bin/llama-server -m $SRD/models/r2b_k101_v131072.gguf --port 18450 -ngl 99 -c 8192 -np 1 -fa on --jinja --seed 0 -t 16 --reasoning-budget 0 -bs \
    --spec-type draft-eagle3 -md $SRD/models/eagle3/sulabh_v32g_q4p.gguf -ngld 99 --spec-draft-n-max 1 --spec-draft-n-ubatch 64 > $L/gen4_srv.log 2>&1 < /dev/null &
  SP=$!; trap "kill $SP 2>/dev/null" EXIT
  until curl -sf localhost:18450/health >/dev/null; do sleep 1; kill -0 $SP || { echo srv died; tail -5 $L/gen4_srv.log; exit 1; }; done
  $PY $SRD/scripts/r3e/gen_tokens_r3e.py http://127.0.0.1:18450 $R/prompts4.jsonl $R/gen4.bin 320 >> $L/gen4.log 2>&1
  kill $SP; wait $SP 2>/dev/null; trap - EXIT
fi
tail -1 $L/gen4.log
[ -f $F/shards4.txt ] || $PY $SRD/scripts/r3e/split_bin.py $R/gen4.bin $F/g4 150 > $F/shards4.txt
CAP="$SRD/llama.cpp-r2/build/bin/llama-eagle3-capture -m $SRD/models/r2b_k101_v131072.gguf -ngl 99 -fa on -c 4096 -b 2048 -ub 512 -t 16 --layers 1,10,19"
for s in $(cat $F/shards4.txt); do
  p=${s%.bin}; [ -f $p.done ] && continue
  $CAP --tok $s --out $p --tail 384 > $L/capture_$(basename $p).log 2>&1 || { echo capture failed $p; exit 1; }
  $PY $SRD/scripts/r3e/compact.py $p fp8 && rm -f $p.feat && touch $p.done || exit 1
done
echo GEN4_CAPTURE_DONE; du -sh $F; df -h / | tail -1
