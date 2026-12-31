"""Calibrate the confirm threshold (and the discard threshold) for the single and ensemble
segmenters, without tuning on the sentence being scored.

For every model and every discard threshold m, the recogniser runs once with confirm=0 and
the segments are kept. The confirm threshold t is then applied offline:
    confirmed = lstm_conf >= t  and  not too short for its class (duration prior)
                [and DTW agrees, in the --dtw-agree variant]

Three ways of choosing (m, t):
  A  rate matching (label-free): the ensemble threshold that confirms the same fraction
     of decoded segments as the single model at its default 0.6;
  B  leave-one-sentence-out CV: pick (m, t) on 19 sentences, score the 20th;
  C  oracle: best (m, t) on all 20 sentences (optimistic upper bound, reference only).

Usage:  python experiments/calibrate_threshold.py  ->  artifacts/calibration.json
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lesco.cli import _load_entries                     # noqa: E402
from lesco.config import Config                         # noqa: E402
from lesco.evaluation import compare, load_glosses, summarize  # noqa: E402
from lesco.features import nfc                          # noqa: E402
from lesco.pipeline import Recognizer, dedup            # noqa: E402

M_GRID = [0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
T_GRID = [round(x, 2) for x in np.arange(0.3, 0.851, 0.025)]
MODELS = {"single": "artifacts/segmenter_single.pt", "ensemble": "artifacts/segmenter_ensemble.pt"}
HANDS = "--hands" in sys.argv          # compare the V-JEPA-only model with the V-JEPA + hands one
if HANDS:
    MODELS = {"single": "artifacts/segmenter_single.pt", "hands": "artifacts/segmenter_hands.pt"}


def collect(cfg, path, entries):
    """segments[m][sentence] = list of (label, lstm_conf, short, dtw_agrees)."""
    out = {}
    for m in M_GRID:
        c = replace(cfg, min_confidence=m, confirm_threshold=0.0, use_hands="hands" in Path(path).name)
        rec = Recognizer(c, Path(path))
        per = {}
        for e in entries:
            segs, _ = rec.transcribe(e)
            rows = []
            for s in segs:
                typical = rec.durations.get(s.final_label, 0.0)
                short = (s.end - s.start) < cfg.min_duration_frac * typical
                agree = s.dtw_label is None or s.dtw_label == s.final_label
                rows.append((s.final_label, s.lstm_conf, short, agree))
            per[nfc(e["name"])] = rows
        out[m] = per
        print(f"  {Path(path).name}  m={m}: {sum(len(v) for v in per.values())} segments", flush=True)
    return out


def hyp(rows, t, dtw_agree=False):
    return dedup([lab for lab, conf, short, agree in rows
                  if conf >= t and not short and (agree or not dtw_agree)])


def score(segs, refs, names, m, t, dtw_agree=False):
    rows = []
    for n in names:
        h = hyp(segs[m][n], t, dtw_agree)
        rows.append({**compare(refs[n], h), "ref": refs[n], "hyp": h, "exact": h == refs[n]})
    s = summarize(rows)
    s["exact"] = sum(r["exact"] for r in rows)
    s["n_hyp"] = sum(len(r["hyp"]) for r in rows)
    s["fp"] = sum(len([g for g in r["hyp"] if g not in r["ref"]]) for r in rows)
    return s, rows


def objective(s, kind):
    if kind == "f1":
        return s["f1"]
    if kind == "ser":
        return -s["SER"]
    if kind == "prec90":   # highest recall with precision >= 0.9
        return s["recall"] if s["precision"] >= 0.9 else -1 + s["precision"]
    raise ValueError(kind)


def best(segs, refs, names, kind, dtw_agree=False):
    cands = [(objective(score(segs, refs, names, m, t, dtw_agree)[0], kind), -abs(t - 0.6), m, t)
             for m in M_GRID for t in T_GRID if t >= m]
    _, _, m, t = max(cands)
    return m, t


def loso(segs, refs, names, kind, dtw_agree=False):
    """Leave-one-sentence-out: thresholds chosen on 19, applied to the held-out one."""
    rows, chosen = [], []
    for n in names:
        train = [x for x in names if x != n]
        m, t = best(segs, refs, train, kind, dtw_agree)
        chosen.append((m, t))
        h = hyp(segs[m][n], t, dtw_agree)
        rows.append({**compare(refs[n], h), "ref": refs[n], "hyp": h, "exact": h == refs[n]})
    s = summarize(rows)
    s["exact"] = sum(r["exact"] for r in rows)
    s["fp"] = sum(len([g for g in r["hyp"] if g not in r["ref"]]) for r in rows)
    ms, ts = zip(*chosen)
    s["chosen_m"] = [float(np.min(ms)), float(np.median(ms)), float(np.max(ms))]
    s["chosen_t"] = [float(np.min(ts)), float(np.median(ts)), float(np.max(ts))]
    return s


def fmt(name, s):
    extra = ""
    if "chosen_t" in s:
        extra = f"   m≈{s['chosen_m'][1]:.2f} t≈{s['chosen_t'][1]:.3f} [{s['chosen_t'][0]:.3f}–{s['chosen_t'][2]:.3f}]"
    return (f"  {name:44s} SER {s['SER']:.3f}  P {s['precision']:.3f}  R {s['recall']:.3f}  "
            f"F1 {s['f1']:.3f}  exact {s['exact']:2d}/20  FP {s['fp']:2d}{extra}")


def main():
    cfg = Config()
    glosses = load_glosses(cfg.glosses_file)
    entries = [e for e in _load_entries(cfg, []) if nfc(e["name"]) in glosses]
    names = [nfc(e["name"]) for e in entries]
    refs = {n: glosses[n]["glosses"] for n in names}
    report = {"m_grid": M_GRID, "t_grid": T_GRID, "models": {}}

    segs = {k: collect(cfg, p, entries) for k, p in MODELS.items()}

    # ---- full curve (descriptive) -------------------------------------------------
    for k in MODELS:
        print(f"\n== {k}: curve at m=0.4 (t sweep) ==")
        curve = []
        for t in T_GRID:
            if t < 0.4:
                continue
            s, _ = score(segs[k], refs, names, 0.4, t)
            curve.append({"t": t, **s})
            print(f"  t={t:.3f}  SER {s['SER']:.3f}  P {s['precision']:.3f}  R {s['recall']:.3f}  "
                  f"F1 {s['f1']:.3f}  exact {s['exact']:2d}  FP {s['fp']:2d}")
        grid = [{"m": m, "t": t, **score(segs[k], refs, names, m, t)[0]} for m in M_GRID for t in T_GRID if t >= m]
        report["models"][k] = {"curve_m0.4": curve, "grid": grid}

    # ---- A: label-free rate matching ------------------------------------------------
    def conf_rate(k, m, t):
        allc = [(c, sh) for rows in segs[k][m].values() for _, c, sh, _ in rows]
        return np.mean([c >= t and not sh for c, sh in allc])

    OTHER = [k for k in MODELS if k != "single"][0]
    target = conf_rate("single", 0.4, 0.6)
    t_match = min(T_GRID, key=lambda t: abs(conf_rate(OTHER, 0.4, t) - target))
    print(f"\n== A. rate matching: single@0.6 confirms {target:.1%} of segments; "
          f"{OTHER} matches at t={t_match} ({conf_rate(OTHER, 0.4, t_match):.1%}) ==")
    results = {}
    results["single  default m=0.4 t=0.6"] = score(segs["single"], refs, names, 0.4, 0.6)[0]
    results[f"{OTHER} default m=0.4 t=0.6"] = score(segs[OTHER], refs, names, 0.4, 0.6)[0]
    results[f"{OTHER} rate-matched t={t_match}"] = score(segs[OTHER], refs, names, 0.4, t_match)[0]
    results[f"{OTHER} rate-matched t={t_match} +dtw-agree"] = score(segs[OTHER], refs, names, 0.4, t_match, True)[0]
    for n, s in results.items():
        print(fmt(n, s))

    # ---- B: leave-one-sentence-out CV --------------------------------------------------
    print("\n== B. leave-one-sentence-out CV (thresholds chosen on the other 19) ==")
    cv = {}
    for k in MODELS:
        for kind in ["f1", "ser", "prec90"]:
            for agree in [False, True]:
                name = f"{k} max-{kind}" + (" +dtw-agree" if agree else "")
                cv[name] = loso(segs[k], refs, names, kind, agree)
                print(fmt(name, cv[name]))

    # ---- C: oracle -----------------------------------------------------------------------
    print("\n== C. oracle (best on all 20; optimistic) ==")
    oracle = {}
    for k in MODELS:
        for kind in ["f1", "ser", "prec90"]:
            m, t = best(segs[k], refs, names, kind)
            s = score(segs[k], refs, names, m, t)[0]
            s["m"], s["t"] = m, t
            oracle[f"{k} max-{kind}"] = s
            print(fmt(f"{k} max-{kind} (m={m}, t={t})", s))

    report.update({"rate_matching": {"target_rate": float(target), "t": t_match, "results": results},
                   "loso_cv": cv, "oracle": oracle})
    out = Path(cfg.artifacts_dir) / ("calibration_hands.json" if HANDS else "calibration.json")
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
