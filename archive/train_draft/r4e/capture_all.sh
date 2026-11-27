#!/bin/bash
# Round 4 E: EAGLE3 feature capture (taps 1,10,19) on the r2b k101 v128k target, compacted to g = fc_stock(feat).
# harness: bf16 (+ fp8 copy for the format check); gen3: 150-seq shards, tail 384 (covers every response, max 320), fp8 g.
# Idempotent: skips shards already compacted (safe to requeue).
set -u
SRD=speedrun; R=$SRD/results/round3_E; F=$SRD/feat_r4e; PY=.venv/bin/python
L=$SRD/logs/r4e; mkdir -p $F $F/h8 $L
CAP="$SRD/llama.cpp-r2/build/bin/llama-eagle3-capture -m $SRD/models/r2b_k101_v131072.gguf -ngl 99 -fa on -c 4096 -b 2048 -ub 512 -t 16 --layers 1,10,19"
if [ ! -f $F/harness.g ]; then
  $CAP --tok $R/harness.bin --out $F/harness --tail 0 > $L/capture_harness.log 2>&1 || { echo harness capture failed; tail -5 $L/capture_harness.log; exit 1; }
  cp $F/harness.tok $F/harness.idx $F/h8/
  $PY $SRD/scripts/r3e/compact.py $F/harness fp8 && mv $F/harness.g8 $F/harness.gs $F/h8/
  $PY $SRD/scripts/r3e/compact.py $F/harness bf16 && rm -f $F/harness.feat
fi
[ -f $F/shards.txt ] || $PY $SRD/scripts/r3e/split_bin.py $R/gen3.bin $F/s 150 > $F/shards.txt
for s in $(cat $F/shards.txt); do
  p=${s%.bin}
  [ -f $p.g8 ] && [ -f $p.done ] && continue
  $CAP --tok $s --out $p --tail 384 > $L/capture_$(basename $p).log 2>&1 || { echo capture failed $p; tail -5 $L/capture_$(basename $p).log; exit 1; }
  tail -1 $L/capture_$(basename $p).log
  $PY $SRD/scripts/r3e/compact.py $p fp8 && rm -f $p.feat && touch $p.done || exit 1
  df -h / | tail -1
done
echo CAPTURE_DONE; du -sh $F
