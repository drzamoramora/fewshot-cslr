#!/bin/zsh
# E27: dictionary cut at the annotated gloss boundaries (upper bound of the cutting step), SI dev only.
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
for k in 10 3; do
  $PY experiments/gsl_run.py --split dev --dict truecuts --per-gloss $k --tag true_k$k 2>&1 | grep -v "Warn\|INFO\|W0000\|I0000\|running WER"
  $PY experiments/gsl_decode_sweep.py true_k$k --mc 0.1 --ct 0.2 --ms 1 --bs 1.0 0.5 0.2 > artifacts/gsl/true_k$k/sweep.log 2>&1
  grep -h "WER\|best" artifacts/gsl/true_k$k/sweep.log
done
echo DONE
