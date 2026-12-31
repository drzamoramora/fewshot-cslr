#!/bin/zsh
# E26: GSL learning curve with the dictionary from isolated clips (the LESCO setting), SI dev only.
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
for k in 1 3 5 10; do
  $PY experiments/gsl_run.py --split dev --dict isolated --per-gloss $k --tag iso_k$k 2>&1 | grep -v "Warn\|INFO\|W0000\|I0000"
  $PY experiments/gsl_decode_sweep.py iso_k$k --mc 0.1 --ct 0.2 --ms 1 --bs 1.0 0.5 0.2 > artifacts/gsl/iso_k$k/sweep.log 2>&1
  grep -h "WER\|best" artifacts/gsl/iso_k$k/sweep.log
done
echo DONE
