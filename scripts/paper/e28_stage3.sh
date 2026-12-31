#!/bin/zsh
# E28 stage 3: WER of the refined k=10 dictionary (F=1, 1 round), SI dev.
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
$PY experiments/gsl_run.py --split dev --per-gloss 10 --refine 1 --refine-folds 1 --tag e28_k10_f1_r1 2>&1 | grep -v "Warn\|INFO\|W0000\|I0000\|running WER"
$PY experiments/gsl_decode_sweep.py e28_k10_f1_r1 --mc 0.1 --ct 0.2 --ms 1 --bs 1.0 0.5 0.2 > artifacts/gsl/e28_k10_f1_r1/sweep.log; cat artifacts/gsl/e28_k10_f1_r1/sweep.log
