"""Model registry: every training run lives in runs/<id>/; runs/best.json names the one
the web app serves.

The best run is chosen by one metric of run.json (default: cross-validated isolated-sign
top-1, a validation metric that never looks at the sentence test set); ties go to the
lower sentence SER. ``select`` can also pin a run by id.
"""
from __future__ import annotations

import json
from pathlib import Path

from .train import RUNS_DIR

METRICS = {                      # name -> (key in run.json "metrics", higher is better)
    "isolated_top1": ("isolated_top1", True),
    "isolated_top3": ("isolated_top3", True),
    "isolated_macro_f1": ("isolated_macro_f1", True),
    "sentence_f1": ("sentence_f1", True),
    "sentence_ser": ("sentence_ser", False),
}
DEFAULT_METRIC = "isolated_top1"


def list_runs(runs_dir: Path = RUNS_DIR) -> list[dict]:
    out = []
    for p in sorted(runs_dir.glob("*/run.json")):
        info = json.loads(p.read_text(encoding="utf-8"))
        if "metrics" in info:                      # finished runs only
            info["dir"] = str(p.parent)
            out.append(info)
    return out


def _key(info: dict, metric: str):
    k, higher = METRICS[metric]
    v = info["metrics"].get(k)
    if v is None:
        return None
    ser = info["metrics"].get("sentence_ser")
    return (v if higher else -v, -(ser if ser is not None else 1e9))


def select_best(metric: str = DEFAULT_METRIC, run_id: str | None = None, runs_dir: Path = RUNS_DIR) -> dict:
    runs = list_runs(runs_dir)
    if not runs:
        raise FileNotFoundError(f"no finished runs in {runs_dir}; run `python -m lesco.system train`")
    if run_id:
        match = [r for r in runs if r["id"] == run_id or r["id"].startswith(run_id)]
        if len(match) != 1:
            raise ValueError(f"run {run_id!r} matches {len(match)} runs")
        best, reason = match[0], "pinned"
    else:
        scored = [(r, _key(r, metric)) for r in runs if _key(r, metric) is not None]
        best = max(scored, key=lambda x: x[1])[0]
        reason = metric
    sel = {"run": best["id"], "selected_by": reason, "metrics": best["metrics"]}
    (runs_dir / "best.json").write_text(json.dumps(sel, indent=2))
    return sel


def best_run_dir(runs_dir: Path = RUNS_DIR) -> Path:
    """runs/best.json, or the best run by the default metric if it is missing."""
    f = runs_dir / "best.json"
    if f.exists():
        d = runs_dir / json.loads(f.read_text())["run"]
        if (d / "run.json").exists():
            return d
    return runs_dir / select_best(runs_dir=runs_dir)["run"]
