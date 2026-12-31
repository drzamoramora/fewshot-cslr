#!/bin/zsh
# E29: unified candidate on GSL SI dev: SPOTER verifier + re-alignment (F 1, R 1), blank sweep.
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
F="Warn\|INFO\|W0000\|I0000\|running WER"
run() {  # k seed
  t=e29_k$1_spoter_r1_s$2
  echo "== $t"
  $PY experiments/gsl_run.py --split dev --per-gloss $1 --refine 1 --refine-folds 1 --verifier spoter --seed $2 --tag $t 2>&1 | grep -v "$F" | grep -E "round|SI dev"
  $PY experiments/gsl_decode_sweep.py $t --mc 0.1 --ct 0.2 --ms 1 --bs 1.0 0.5 0.2 > artifacts/gsl/$t/sweep.log; cat artifacts/gsl/$t/sweep.log
}
for s in 13 14 15; do run 3 $s; done
run 10 13
