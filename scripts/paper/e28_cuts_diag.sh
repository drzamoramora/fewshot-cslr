#!/bin/zsh
# E28: verifier-based re-alignment of the DP cuts; cut-quality diagnostic only (training sentences).
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
for f in 1 2; do
  echo "== k3 folds $f"
  $PY experiments/gsl_run.py --split dev --per-gloss 3 --refine 2 --refine-folds $f --cuts-only --tag e28_cuts_k3_f$f 2>&1 | grep -v "Warn\|INFO\|W0000\|I0000"
done
