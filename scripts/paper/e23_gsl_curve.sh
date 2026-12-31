#!/bin/zsh
# GSL learning curve on SI dev: examples per gloss 1, 3, 5, 10 (seed 13), decoding thresholds swept on dev.
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
for k in 1 3 5 10; do
  $PY experiments/gsl_run.py --split dev --per-gloss $k --tag curve_k$k 2>&1 | grep -E "glosses,|SI dev"
  $PY experiments/gsl_decode_sweep.py curve_k$k 2>&1 | grep "^best"
done
echo DONE
