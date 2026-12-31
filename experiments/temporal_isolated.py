"""Isolated signs: mean-vector prototype vs DTW vs learned temporal classifier,
with V-JEPA only and with V-JEPA + hands. Every video is tested by a model/prototypes
that did not see it."""
import sys, time, json
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesco.config import Config
from lesco.pipeline import bank_and_norm, active_mean, FeatureSet, DTWScorer
from lesco.classifier import leave_one_out
from lesco.temporal import crossval_temporal

cfg = Config()
bank, norm = bank_and_norm(cfg)
L, act = bank["labels"], bank["seq_active"]
focus = ["yo", "mi", "madre", "ahi", "ellos", "atropellar", "chocar", "tener", "fosforo", "ataquecorazon"]
report = {}

def show(name, r):
    pc = r["per_class"]
    print(f"{name:34s} top-1 {r['top1']:.3f}  top-3 {r.get('top3', float('nan')):.3f}  "
          + " ".join(f"{c}={pc[c]:.2f}" for c in focus if c in pc), flush=True)
    report[name] = {k: r[k] for k in ("top1", "top3", "per_class") if k in r}

for hands in [False, True]:
    fs = FeatureSet(replace(cfg, use_hands=hands), bank, norm)
    tag = "V-JEPA + hands" if hands else "V-JEPA"
    show(f"{tag}: mean prototype", leave_one_out(active_mean(fs.bank_seqs, act), L, center=False))
    d = DTWScorer(fs.bank_seqs, act, L, sorted(set(L)))
    print(f"{tag + ': DTW':34s} top-1 {d.loo_acc:.3f}", flush=True)
    report[f"{tag}: DTW"] = {"top1": d.loo_acc}
    t = time.time()
    show(f"{tag}: temporal classifier", crossval_temporal(fs.bank_seqs, act, L, cfg))
    print(f"   ({time.time() - t:.0f}s)")
Path(cfg.artifacts_dir, "temporal_isolated.json").write_text(json.dumps(report, indent=1))
