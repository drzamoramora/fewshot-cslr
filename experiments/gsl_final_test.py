"""GSL SI evaluation of the frozen method (E29), without retraining.

Loads trained run directories (artifacts/gsl/<tag>/, trained on SI train only) and decodes
with the frozen rule:
  blank_scale 0.2,
  min_confidence = 15.2 / K, confirm_threshold = 22.8 / K (K = number of classes),
  min_segment_steps = round(0.3 x median active steps of the dictionary examples).
WER with a 95 % bootstrap interval over sentences (2,000 resamples).

The test split is read only with --i-am-running-the-final-test: the method was frozen on SI dev
(RESEARCH_LOG E29), and the test is run once.

Usage:
  .venv/bin/python experiments/gsl_final_test.py --split dev                     # sanity check
  .venv/bin/python experiments/gsl_final_test.py --split test --i-am-running-the-final-test
Output: artifacts/gsl_final/<split>.json
"""
import argparse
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

# Pre-declared runs (selected and frozen on SI dev, E28/E29): re-aligned dictionary, GRU verifier.
RUNS = {"k3_s13": "e28_k3_f1_r1", "k3_s14": "e28_k3_r1_s14", "k3_s15": "e28_k3_r1_s15",
        "k10_s13": "e28_k10_f1_r1", "k10_s14": "e29_k10_gru_r1_s14"}
ALPHA_MC, ALPHA_CT, BETA_MS, BLANK = 15.2, 22.8, 0.3, 0.2

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "test"], default="dev")
ap.add_argument("--i-am-running-the-final-test", dest="final", action="store_true")
ap.add_argument("--runs", nargs="*", default=list(RUNS))
args = ap.parse_args()
if args.split == "test" and not args.final:
    sys.exit("refusing to read SI test without --i-am-running-the-final-test")

GSL = ROOT / "external" / "GSL"
rows = [l.split("|") for l in (GSL / f"meta/split/GSL_split/GSL_continuous/gsl_split_SI_{args.split}.csv")
        .read_text(encoding="utf-8").splitlines()]
out_dir = ROOT / "artifacts" / "gsl_final"
out_dir.mkdir(parents=True, exist_ok=True)


def frozen_decode(rec: SignRecognizer) -> dict:
    K = len(rec.labels)
    med = float(np.median([max(1, int(a.sum())) for a in rec.bank["actives"]]))
    return {"min_confidence": ALPHA_MC / K, "confirm_threshold": ALPHA_CT / K,
            "min_segment_steps": max(1, int(round(BETA_MS * med))), "blank_scale": BLANK}


def bootstrap(rows_out, n=2000, seed=0):
    rng = np.random.RandomState(seed)
    e = np.array([r["errors"] for r in rows_out], float)
    m = np.array([r["ref_len"] for r in rows_out], float)
    w = [e[i].sum() / m[i].sum() for i in (rng.randint(0, len(e), len(e)) for _ in range(n))]
    return [float(np.percentile(w, 2.5)), float(np.percentile(w, 97.5))]


results = {}
for name in args.runs:
    rec = SignRecognizer(ROOT / "artifacts" / "gsl" / RUNS[name])
    dec = frozen_decode(rec)
    rec.cfg = replace(rec.cfg, **dec)
    cache, out, per = {}, [], []
    for p, g in rows:
        folder, sent = p.split("/")[-2:]
        if folder not in cache:
            cache = {folder: dict(np.load(GSL / "landmarks" / f"{folder}.npz"))}
        z = cache[folder]
        lm = {"hands": z[f"{sent}/hands"].astype(np.float32), "pose": z[f"{sent}/pose"].astype(np.float32),
              "times": z[f"{sent}/times"]}
        segs = rec.transcribe_steps(*rec.features(lm))
        hyp = dedup([s["label"] for s in segs if s["status"] == "confirmed"])
        ref = g.split()
        out.append({**compare(ref, hyp), "ref": ref, "hyp": hyp})
        per.append({"key": f"{folder}/{sent}", "ref": ref, "hyp": hyp})
    s = summarize(out)
    results[name] = {"run": RUNS[name], "decode": dec, "WER": s["SER"], "precision": s["precision"],
                     "recall": s["recall"], "exact": s["sentence_acc"], "n": len(out), "per_sentence": per}
    results[name]["WER_ci95"] = bootstrap(out)
    ci = results[name]["WER_ci95"]
    print(f"{name} ({RUNS[name]}): WER {s['SER']:.3f}" + f" [{ci[0]:.3f}, {ci[1]:.3f}]" +
          f"  P {s['precision']:.3f}  R {s['recall']:.3f}  exact {s['sentence_acc']:.3f}  decode {dec}", flush=True)
for k in ("k3", "k10"):
    w = [v["WER"] for n, v in results.items() if n.startswith(k + "_")]
    if w:
        print(f"{k}: WER {np.mean(w):.3f} ± {np.std(w):.3f} over {len(w)} seeds")
(out_dir / f"{args.split}.json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=float))
