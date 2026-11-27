#!/bin/bash
bash speedrun/scripts/r4e/train.sh A "--steps 2000 --lr 2e-5 --kl 0.3 --ttt 4 --accum 4 --eval-every 250 --max-minutes 140"
