#!/bin/zsh
# E28 stage 2: WER of the refined k=3 dictionary (1 fold, 1 round) + cut diagnostic at k=10.
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
F="Warn\|INFO\|W0000\|I0000\|running WER"
echo "== k3 f1 r1 full"
$PY experiments/gsl_run.py --split dev --per-gloss 3 --refine 1 --refine-folds 1 --tag e28_k3_f1_r1 2>&1 | grep -v "$F"
$PY experiments/gsl_decode_sweep.py e28_k3_f1_r1 --mc 0.1 --ct 0.2 --ms 1 --bs 1.0 0.5 0.2 > artifacts/gsl/e28_k3_f1_r1/sweep.log; tail -1 artifacts/gsl/e28_k3_f1_r1/sweep.log
for f in 1 2; do
  echo "== k10 folds $f"
  $PY experiments/gsl_run.py --split dev --per-gloss 10 --refine 2 --refine-folds $f --cuts-only --tag e28_cuts_k10_f$f 2>&1 | grep -v "$F"
done
