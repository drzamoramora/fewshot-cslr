#!/bin/zsh
# E28: seeds 14, 15 at k=3, DP cuts vs re-aligned (F 1, R 1), SI dev, same decode sweep.
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
F="Warn\|INFO\|W0000\|I0000\|running WER"
for s in 14 15; do
  for r in 0 1; do
    t=e28_k3_r${r}_s$s
    echo "== $t"
    $PY experiments/gsl_run.py --split dev --per-gloss 3 --refine $r --refine-folds 1 --seed $s --tag $t 2>&1 | grep -v "$F" | grep -E "round|SI dev"
    $PY experiments/gsl_decode_sweep.py $t --mc 0.1 --ct 0.2 --ms 1 --bs 1.0 0.5 0.2 > artifacts/gsl/$t/sweep.log; cat artifacts/gsl/$t/sweep.log
  done
done
