"""Command line for the landmark-only LESCO recogniser.

    python -m lesco.system train                    # train + evaluate + register, select best
    python -m lesco.system train --sweep            # every feature set (and --seeds ...)
    python -m lesco.system runs                     # list runs and their metrics
    python -m lesco.system select [--by METRIC | --run ID]
    python -m lesco.system evaluate [--run ID]      # sentence metrics of a run again
    python -m lesco.system recognize VIDEO [...]    # signs in a video file (best run)

New videos: put dictionary examples in LESCO-Signs/<sign>/ and sentences in LESCO-Sentences/
(with their reference in data/sentence_glosses.json), then run ``train``. Only the new
videos go through MediaPipe.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from .features import DEFAULT_FEATURES, FEATURE_SETS  # noqa: E402
from .registry import DEFAULT_METRIC, METRICS, best_run_dir, list_runs, select_best  # noqa: E402
from .train import RUNS_DIR, reevaluate, train_run  # noqa: E402


def _run_dir(run: str | None) -> Path:
    if not run:
        return best_run_dir()
    match = [p for p in RUNS_DIR.iterdir() if p.is_dir() and p.name.startswith(run)]
    if len(match) != 1:
        sys.exit(f"run {run!r} matches {len(match)} runs")
    return match[0]


def cmd_train(a):
    feats = list(FEATURE_SETS) if a.sweep else [a.features]
    for f in feats:
        for s in a.seeds:
            train_run(f, seed=s, cv_repeats=a.cv_repeats, name=a.name)
    if not a.no_select:
        sel = select_best(a.select_by)
        print(f"\nBest run ({sel['selected_by']}): {sel['run']}")


def cmd_runs(a):
    runs = list_runs()
    best = json.loads((RUNS_DIR / "best.json").read_text())["run"] if (RUNS_DIR / "best.json").exists() else None
    if not runs:
        print("no runs yet")
        return
    fmt = lambda v: "  -  " if v is None else f"{v:.3f}"
    print(f"  {'run':44s} {'iso top1':>8s} {'iso top3':>8s} {'sent SER':>8s} {'sent F1':>8s}")
    for r in runs:
        m = r["metrics"]
        print(f"{'*' if r['id'] == best else ' '} {r['id']:44s} {fmt(m['isolated_top1']):>8s} "
              f"{fmt(m['isolated_top3']):>8s} {fmt(m['sentence_ser']):>8s} {fmt(m['sentence_f1']):>8s}")
    print("\n* = served by the web app (runs/best.json)")


def cmd_select(a):
    sel = select_best(a.by, a.run)
    print(f"Best run ({sel['selected_by']}): {sel['run']}")


def cmd_evaluate(a):
    reevaluate(_run_dir(a.run))


def cmd_recognize(a):
    from .recognizer import SignRecognizer
    rec = SignRecognizer(_run_dir(a.run))
    for v in a.videos:
        r = rec.analyze_video(v)
        print(f"\n{Path(v).name}  ({r['duration']:.1f} s, {r['seconds']:.1f} s to process)")
        for s in r["segments"]:
            alts = ", ".join(f"{c['label']} {c['score']:.2f}" for c in s["candidates"][1:])
            print(f"  {s['start']:6.2f}-{s['end']:6.2f}  {s['label']:14s} {s['confidence']:.2f}  {s['status']:9s} | {alts}")
        print(f"  signs: {r['text']}")
        one = r["as_one_sign"]
        print("  as one sign: " + ", ".join(f"{c['label']} {c['score']:.2f}" for c in one["candidates"])
              + ("  (below threshold)" if one["rejected"] else ""))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lesco.system", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train, evaluate and register a run")
    t.add_argument("--features", default=DEFAULT_FEATURES, choices=list(FEATURE_SETS))
    t.add_argument("--sweep", action="store_true", help="train every feature set")
    t.add_argument("--seeds", type=int, nargs="+", default=[13])
    t.add_argument("--cv-repeats", type=int, default=5)
    t.add_argument("--name", default=None, help="label added to the run id")
    t.add_argument("--select-by", default=DEFAULT_METRIC, choices=list(METRICS))
    t.add_argument("--no-select", action="store_true", help="do not update runs/best.json")
    t.set_defaults(fn=cmd_train)
    sub.add_parser("runs", help="list runs").set_defaults(fn=cmd_runs)
    s = sub.add_parser("select", help="choose the run the web app serves")
    s.add_argument("--by", default=DEFAULT_METRIC, choices=list(METRICS))
    s.add_argument("--run", default=None, help="pin this run id (prefix is enough)")
    s.set_defaults(fn=cmd_select)
    e = sub.add_parser("evaluate", help="re-run the sentence evaluation of a run")
    e.add_argument("--run", default=None)
    e.set_defaults(fn=cmd_evaluate)
    r = sub.add_parser("recognize", help="recognise the signs in video files")
    r.add_argument("videos", nargs="+")
    r.add_argument("--run", default=None)
    r.set_defaults(fn=cmd_recognize)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
