"""Isolated-sign leave-one-video-out with V-JEPA, MediaPipe hands, and both."""
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesco.config import Config
from lesco.pipeline import bank_and_norm, active_mean
from lesco.classifier import leave_one_out
from lesco.hands import HandFeaturizer

cfg = Config()
bank, norm = bank_and_norm(cfg)
L, act = bank["labels"], bank["seq_active"]
jepa = norm.bank_seqs(bank)
hf1 = HandFeaturizer(replace(cfg, hand_weight=1.0), bank, jepa)
J = active_mean(jepa, act)
H = active_mean(hf1.bank_steps, act)          # weight 1.0 scale
focus = ["yo", "mi", "madre", "ahi", "ellos", "atropellar", "chocar", "tener", "fosforo", "ataquecorazon"]

def run(name, X):
    r = leave_one_out(X, L, center=False)
    pc = r["per_class"]
    yo_mi = sum(1 for t, p, _ in r["confusions"] if {t, p} in ({"yo", "mi"}, {"ahi", "ellos"}))
    print(f"{name:28s} top-1 {r['top1']:.3f}  top-3 {r['top3']:.3f}  yo↔mi/ahi↔ellos conf {yo_mi}  "
          + " ".join(f"{c}={pc[c]:.2f}" for c in focus))
    return r

print(f"{len(L)} videos, {len(set(L))} classes")
run("clip emb (current eval)", norm.bank_clip(bank))
run("JEPA active steps", J)
run("hands only", H)
for w in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
    run(f"JEPA + hands w={w}", np.concatenate([J, H * w], 1))
