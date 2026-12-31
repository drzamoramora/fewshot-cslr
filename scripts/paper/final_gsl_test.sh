#!/bin/zsh
# Final GSL SI test, run once with the method frozen on dev (RESEARCH_LOG E29).
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
F="W0000\|I0000\|INFO\|Warn"
echo "== sentences"
$PY experiments/gsl_final_test.py --split test --i-am-running-the-final-test 2>&1 | grep -v "$F"
echo "== isolated"
$PY experiments/gsl_isolated.py --split test --k 1 3 5 10 all --arch gru spoter 2>&1 | grep -v "$F"
echo DONE
