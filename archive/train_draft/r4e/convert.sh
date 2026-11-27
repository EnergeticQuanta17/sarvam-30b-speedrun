#!/bin/bash
# Round 4 E: HF-format head -> GGUF pure Q4_K (same recipe as sulabh_v32g_q4p: convert_eagle3.py f16, llama-quantize --pure Q4_K).
# usage: convert.sh HF_DIR OUT.gguf [extra convert args e.g. --vocab-ids ...]   (CPU only)
set -eu
SRD=speedrun; PY=.venv/bin/python
HF=$1; OUT=$2; shift 2
$PY $SRD/scripts/phase4/convert_eagle3.py $HF ${OUT%.gguf}.f16.gguf --extract-layers 1,10,19 --outtype f16 "$@"
CUDA_VISIBLE_DEVICES= $SRD/llama.cpp-r2/build/bin/llama-quantize --pure ${OUT%.gguf}.f16.gguf $OUT Q4_K 8 > /dev/null 2>&1
rm -f ${OUT%.gguf}.f16.gguf; ls -la $OUT
