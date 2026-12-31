"""Decoding thresholds for GSL, tuned on the SI dev split only (no retraining).

The decoder thresholds (min_confidence, confirm_threshold) were set on LESCO's 38 signs.
With 306 GSL glosses the segmenter's posteriors are flatter, so they are re-chosen here on
SI dev from a trained run directory (artifacts/gsl/<tag>/). The chosen values are written to
<tag>/decode.json and used unchanged on SI test.
Usage: .venv/bin/python experiments/gsl_decode_sweep.py <tag> [--limit N]
"""
import argparse
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.evaluation import compare, summarize  # noqa: E402
from lesco.pipeline import dedup  # noqa: E402
from lesco.system.recognizer import SignRecognizer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--mc", type=float, nargs="+", default=[0.1, 0.25], help="min_confidence values")
ap.add_argument("--ct", type=float, nargs="+", default=[0.2, 0.35, 0.5], help="confirm_threshold values")
ap.add_argument("--ms", type=int, nargs="+", default=[1, 2], help="min_segment_steps values")
ap.add_argument("--bs", type=float, nargs="+", default=[1.0], help="blank_scale values (E25)")
ap.add_argument("--extend", action="store_true",
                help="add these points to the grid already in decode.json and re-pick the best")
args = ap.parse_args()
run = ROOT / "artifacts" / "gsl" / args.tag
sys.argv = [sys.argv[0]]                       # gsl_run's parser must not see our arguments
GSL = ROOT / "external" / "GSL"
rows = [l.split("|") for l in (GSL / "meta/split/GSL_split/GSL_continuous/gsl_split_SI_dev.csv")
        .read_text(encoding="utf-8").splitlines()]
if args.limit:
    rows = rows[:args.limit]
rec = SignRecognizer(run)
base = rec.cfg
cache, data = {}, []
for p, g in rows:
    folder, sent = p.split("/")[-2:]
    if folder not in cache:
        cache = {folder: dict(np.load(GSL / "landmarks" / f"{folder}.npz"))}
    z = cache[folder]
    lm = {"hands": z[f"{sent}/hands"].astype(np.float32), "pose": z[f"{sent}/pose"].astype(np.float32),
          "times": z[f"{sent}/times"]}
    data.append((g.split(), *rec.features(lm)))

results = []
grid = list(itertools.product(args.mc, args.ct, args.ms, args.bs))   # default: E23; lower edge: E24; blank: E25
old = json.loads((run / "decode.json").read_text())["grid"] if args.extend else []
done = {(r["min_confidence"], r["confirm_threshold"], r["min_segment_steps"], r.get("blank_scale", 1.0))
        for r in old}
grid = [g for g in grid if g not in done]
results.extend(old)
for mc, ct, ms, bs in grid:
    rec.cfg = replace(base, min_confidence=mc, confirm_threshold=ct, min_segment_steps=ms, blank_scale=bs)
    out = []
    for ref, f, t in data:
        segs = rec.transcribe_steps(f, t)
        hyp = dedup([s["label"] for s in segs if s["status"] == "confirmed"])
        out.append({**compare(ref, hyp), "ref": ref, "hyp": hyp})
    s = summarize(out)
    results.append({"min_confidence": mc, "confirm_threshold": ct, "min_segment_steps": ms, "blank_scale": bs,
                    "WER": s["SER"], "precision": s["precision"], "recall": s["recall"]})
    print(f"min_conf {mc:.2f} confirm {ct:.2f} min_steps {ms} blank {bs:.2f}: WER {s['SER']:.3f}  P {s['precision']:.3f}  R {s['recall']:.3f}",
          flush=True)
best = min(results, key=lambda r: r["WER"])
print("best:", best)
(run / "decode.json").write_text(json.dumps({"best": best, "grid": results, "n_dev": len(data)}, indent=1))
