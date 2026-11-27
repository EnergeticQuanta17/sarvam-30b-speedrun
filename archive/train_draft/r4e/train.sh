#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Round 4 E: one fine-tune variant (resumable). usage: train.sh NAME "trainer args"
# Checkpoints in speedrun/ckpt_r4e/NAME (deleted when finished), final HF-format head in speedrun/models/eagle3_hf/r4e_NAME.
set -u
SRD=speedrun; F=$SRD/feat_r4e; PY=.venv/bin/python
NAME=$1; X=$2
D=""; M=""
SH="$F/shards.txt"; [ "${ALL:-0}" = 1 ] && SH="$F/shards.txt $F/shards4.txt"   # ALL=1: gen3 + gen4
for s in $(cat $SH); do p=${s%.bin}; D="$D,$p"; M="$M,$s.ids"; done
D=${D#,}; M=${M#,}
echo "[$(date +%T)] train $NAME restart=${RESTART_COUNT:-0} args: $X"
$PY $SRD/scripts/r4e/train_r4e.py --data $D --meta $M --harness $F/harness --harness-meta $SRD/results/round3_E/harness.bin.ids \
  --out $SRD/models/eagle3_hf/r4e_$NAME --ckpt $SRD/ckpt_r4e/$NAME $X
