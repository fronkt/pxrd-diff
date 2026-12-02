export PYTHONIOENCODING=utf-8
# Null-pattern test of the v22 checkpoint (JAC R2, Section 5.5). Outputs go to $OUT (default: a temp folder).
ROOT=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
HERE=$ROOT/paper/submissions/JAC-R2/analysis/denoiser_collapse
S=${OUT:-${TMPDIR:-/tmp}/nulltest}
CK=${CK:-$ROOT/runs/gpu_v22_jac/ckpt_final.pt}
mkdir -p "$S"
for mode in ${MODES:-real null}; do
  python -X utf8 -I $HERE/run_null.py $mode --ckpt $CK --n 40 --n-samples 20 --ensemble-eta 0.0 --refine-steps 200     --refine-lr 1e-3 --ddim-steps 50 --true-lattice --seed 0 --batch-size 8     --out-json $S/$mode.json --per-sample-json $S/$mode.jsonl > $S/$mode.log 2>&1
  echo "$mode rc=$?" >> $S/status
done
