"""Sweep the segment-decoding durations (smoothing, minimum segment length, minimum
confidence, merge gap) on the 20 sentences with a fixed model.

Reports the default, the best setting on all 20 (optimistic), and leave-one-sentence-out
CV (setting chosen on 19, scored on the 20th), which is the honest estimate.

Usage:  python experiments/decode_sweep.py  ->  artifacts/decode_sweep.json
"""
from __future__ import annotations

import itertools
import json
import sys
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lesco.cli import _load_entries                         # noqa: E402
from lesco.config import Config                             # noqa: E402
from lesco.evaluation import compare, load_glosses, summarize  # noqa: E402
from lesco.features import nfc                              # noqa: E402
from lesco.pipeline import Recognizer, dedup                # noqa: E402

SMOOTH = [1, 2, 3, 4, 5]          # steps (x 0.133 s)
MIN_STEPS = [2, 3, 4]
MIN_CONF = [0.3, 0.35, 0.4, 0.45]
MERGE_GAP = [0.4, 0.7, 1.0]       # seconds
DEFAULT = (3, 3, 0.4, 0.7)


def main():
    cfg = Config()
    rec = Recognizer(cfg, cfg.segmenter_path)
    glosses = load_glosses(cfg.glosses_file)
    entries = [e for e in _load_entries(cfg, []) if nfc(e["name"]) in glosses]
    names = [nfc(e["name"]) for e in entries]
    refs = {n: glosses[n]["glosses"] for n in names}

    feats = {id(e): rec.features.sentence(e) for e in entries}       # cache features
    rec.features.sentence = lambda e: feats[id(e)]

    hyps = {}
    grid = list(itertools.product(SMOOTH, MIN_STEPS, MIN_CONF, MERGE_GAP))
    for k, g in enumerate(grid):
        sm, ms, mc, mg = g
        rec.cfg = replace(cfg, smooth_steps=sm, min_segment_steps=ms, min_confidence=mc, merge_gap=mg)
        hyps[g] = {}
        for e, n in zip(entries, names):
            segs, _ = rec.transcribe(e)
            hyps[g][n] = dedup([s.final_label for s in segs if s.status == "confirmed"])
        if k % 20 == 0:
            print(f"  {k}/{len(grid)}", flush=True)

    def score(g, subset):
        rows = [{**compare(refs[n], hyps[g][n]), "ref": refs[n], "hyp": hyps[g][n]} for n in subset]
        return summarize(rows)

    def key(g, subset):
        s = score(g, subset)
        # lower SER first, then higher F1, then closest to the default
        dist = sum(a != b for a, b in zip(g, DEFAULT))
        return (-round(s["SER"], 6), round(s["f1"], 6), -dist)

    fmt = lambda g, s: (f"smooth {g[0]} ({g[0] * 0.133:.2f}s)  min {g[1]} steps ({g[1] * 0.133:.2f}s)  "
                        f"conf {g[2]:.2f}  merge {g[3]:.1f}s  |  SER {s['SER']:.3f}  P {s['precision']:.3f}  "
                        f"R {s['recall']:.3f}  F1 {s['f1']:.3f}  acc {s['sign_acc']:.3f}  "
                        f"exact {s['sentence_acc'] * len(names):.0f}/{len(names)}")

    report = {"grid": [{"smooth": g[0], "min_steps": g[1], "min_conf": g[2], "merge_gap": g[3],
                        **score(g, names)} for g in grid]}
    print("\n== default ==")
    print("  " + fmt(DEFAULT, score(DEFAULT, names)))

    ranked = sorted(grid, key=lambda g: key(g, names), reverse=True)
    print("\n== best 10 on all 20 sentences (optimistic) ==")
    for g in ranked[:10]:
        print("  " + fmt(g, score(g, names)))

    # how much each parameter matters on its own (others at default)
    print("\n== one parameter at a time (others at default) ==")
    for i, (name, vals) in enumerate([("smooth", SMOOTH), ("min_steps", MIN_STEPS),
                                      ("min_conf", MIN_CONF), ("merge_gap", MERGE_GAP)]):
        for v in vals:
            g = list(DEFAULT)
            g[i] = v
            g = tuple(g)
            print(f"  {name:9s} {v!s:5s}  " + fmt(g, score(g, names)).split("|  ")[1])

    rows, chosen = [], []
    for n in names:
        train = [x for x in names if x != n]
        g = max(grid, key=lambda g: key(g, train))
        chosen.append(g)
        rows.append({**compare(refs[n], hyps[g][n]), "ref": refs[n], "hyp": hyps[g][n]})
    cv = summarize(rows)
    from collections import Counter
    print("\n== leave-one-sentence-out CV (setting chosen on the other 19) ==")
    print(f"  SER {cv['SER']:.3f}  P {cv['precision']:.3f}  R {cv['recall']:.3f}  F1 {cv['f1']:.3f}  "
          f"acc {cv['sign_acc']:.3f}  exact {cv['sentence_acc'] * len(names):.0f}/{len(names)}")
    print("  settings chosen:", Counter(chosen).most_common(4))
    report.update({"default": score(DEFAULT, names), "best": [dict(zip(
        ["smooth", "min_steps", "min_conf", "merge_gap"], g)) | score(g, names) for g in ranked[:10]],
        "loso_cv": cv, "loso_chosen": [list(g) for g in chosen]})
    out = cfg.artifacts_dir / "decode_sweep.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=float))
    print(f"\nReport written to {out}")


if __name__ == "__main__":
    main()
