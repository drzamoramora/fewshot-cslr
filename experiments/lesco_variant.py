"""LESCO check for a method change chosen on GSL dev, so one method serves both corpora (E25).

Trains the deployed landmark system (lesco.system.train_run, E8 protocol for the isolated
cross-validation) with config overrides, on several seeds, and reports the 20 development
sentences (SER, confirmed signs) and isolated top-1. Run directories go to a temp folder and
are deleted; results are appended to artifacts/lesco_variants/results.json.

Usage:
  .venv/bin/python experiments/lesco_variant.py --set verifier_arch=spoter --seeds 13 14 15
  .venv/bin/python experiments/lesco_variant.py --set blank_scale=0.5
  .venv/bin/python experiments/lesco_variant.py            # baseline (no overrides)
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.system.features import DEFAULT_FEATURES  # noqa: E402
from lesco.system.train import train_run  # noqa: E402


def parse(v: str):
    for t in (int, float):
        try:
            return t(v)
        except ValueError:
            pass
    return {"true": True, "false": False}.get(v.lower(), v)


ap = argparse.ArgumentParser()
ap.add_argument("--set", nargs="*", default=[], help="config overrides key=value")
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15])
ap.add_argument("--cv-repeats", type=int, default=5)
args = ap.parse_args()
over = {k: parse(v) for k, v in (s.split("=", 1) for s in args.set)}
name = ",".join(f"{k}={v}" for k, v in over.items()) or "baseline"
out = ROOT / "artifacts" / "lesco_variants"
tmp = out / "runs"
out.mkdir(parents=True, exist_ok=True)
res_path = out / "results.json"
results = json.loads(res_path.read_text()) if res_path.exists() else {}

rows = []
for seed in args.seeds:
    t0 = time.time()
    run = train_run(DEFAULT_FEATURES, seed=seed, cv_repeats=args.cv_repeats, name="variant", runs_dir=tmp,
                    log=lambda *_: None, **over)
    m = json.loads((run / "metrics.json").read_text())
    shutil.rmtree(run)
    s = m["sentences"]["confirmed"]
    iso = m["isolated"]
    top1 = iso.get("top1", iso.get("temporal", {}).get("top1")) if isinstance(iso, dict) else None
    row = {"seed": seed, "SER": s["SER"], "precision": s["precision"], "recall": s["recall"],
           "sentence_acc": s["sentence_acc"], "isolated_top1": top1, "seconds": time.time() - t0}
    rows.append(row)
    print(f"{name} seed {seed}: SER {s['SER']:.3f}  P {s['precision']:.3f}  R {s['recall']:.3f}  "
          f"exact {s['sentence_acc']:.2f}  isolated top-1 {top1}  ({row['seconds']:.0f}s)", flush=True)
ser = [r["SER"] for r in rows]
print(f"{name}: SER {np.mean(ser):.3f} ± {np.std(ser):.3f} over {len(rows)} seeds")
results[name] = {"overrides": over, "rows": rows, "SER_mean": float(np.mean(ser)), "SER_std": float(np.std(ser))}
res_path.write_text(json.dumps(results, indent=1))
shutil.rmtree(tmp, ignore_errors=True)
