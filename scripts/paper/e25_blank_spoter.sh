#!/bin/zsh
# E25: SPOTER verifier and blank penalty, measured on GSL SI dev and on LESCO with the same settings.
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
for k in 10 3; do
  $PY experiments/gsl_swap_verifier.py curve_k$k spoter
  $PY experiments/gsl_decode_sweep.py curve_k${k}_spoter --mc 0.1 --ct 0.2 --ms 1 --bs 1.0 0.5 > artifacts/gsl/curve_k${k}_spoter/sweep.log 2>&1
  grep -h "WER\|best" artifacts/gsl/curve_k${k}_spoter/sweep.log
done
$PY experiments/lesco_variant.py
$PY experiments/lesco_variant.py --set verifier_arch=spoter
$PY experiments/lesco_variant.py --set blank_scale=0.5
$PY experiments/lesco_variant.py --set verifier_arch=spoter blank_scale=0.5
echo DONE
