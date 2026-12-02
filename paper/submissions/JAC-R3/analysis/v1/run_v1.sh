#!/bin/bash
# Phase 20 V1: rerun the indexing benchmark with per-row vc_k + raw_params (CPU, 8 shards).
cd "$(dirname "$0")/../../../../.."
OUT=paper/submissions/JAC-R3/analysis/v1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for s in 0 250 500 750; do
  python scripts/09_index_benchmark.py --n 250 --start $s --system-mode given \
    --out $OUT/given_$s.json > $OUT/given_$s.log 2>&1 &
  python scripts/09_index_benchmark.py --n 250 --start $s --system-mode unknown --unknown-rule dewolff \
    --out $OUT/unknown_$s.json > $OUT/unknown_$s.log 2>&1 &
done
wait
echo ALLDONE
