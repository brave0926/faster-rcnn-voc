#!/usr/bin/env bash
# Runs the full comparison: default vs square anchors, then plots.
# Usage: ./run_all.sh                          (official: 12 epochs)
#        EPOCHS=2 OUT=runs_test ./run_all.sh   (quick check)
set -e
export PYTHONUNBUFFERED=1
EPOCHS=${EPOCHS:-12}
OUT=${OUT:-runs}
WORKERS=${WORKERS:-8}
BS=${BS:-8}
for A in default square; do
  python train.py --anchors $A --epochs $EPOCHS --batch-size $BS --workers $WORKERS --out $OUT
done
python plot.py --runs $OUT
