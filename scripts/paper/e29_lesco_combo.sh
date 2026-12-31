#!/bin/zsh
cd "$(dirname "$0")/../.."  # repository root
PY=.venv/bin/python
$PY experiments/lesco_variant.py --set verifier_arch=spoter blank_scale=0.5 realign_rounds=1 --seeds 13 14 15
$PY experiments/lesco_variant.py --set verifier_arch=spoter blank_scale=0.2 realign_rounds=1 --seeds 13 14 15
