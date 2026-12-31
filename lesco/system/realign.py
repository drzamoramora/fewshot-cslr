"""Verifier-based re-alignment of the active span of each dictionary example (E28).

The verifier is trained on the current spans; then each example's span is re-chosen to
maximise

    log p(label | window) - speed[start] - speed[end]

The window is the span plus the same context margin (2 steps) used on GSL. The speed term is
the hand speed at the span edges, divided by its 90th percentile within the example (signs
start and end where the hands slow down).

This is the score of the GSL cut re-alignment (experiments/gsl_run.py --refine). Only the
search space differs, because the initial estimate differs:
  - GSL sentences: all k-segment cuts (DP, length prior T/k);
  - LESCO isolated clips: one span within +-window steps of the motion-mask span.
"""
from __future__ import annotations

import numpy as np

from ..config import Config
from ..temporal import TemporalClassifier, _active_span, train_temporal

MARGIN_STEPS = 2          # = ceil(4 frames / TUBELET), as in the GSL refinement


def step_speed_cost(frame_speed: np.ndarray, n: int, tubelet: int) -> np.ndarray:
    """Per-step hand speed, divided by its 90th percentile."""
    sp = np.nan_to_num(np.asarray(frame_speed, float), nan=0.0)
    sp = np.array([sp[i * tubelet:(i + 1) * tubelet].mean() if i * tubelet < len(sp) else 0.0 for i in range(n)])
    return sp / (np.percentile(sp, 90) + 1e-6)


def realign_actives(seqs: list[np.ndarray], actives: list[np.ndarray], labels: list[str],
                    speed_costs: list[np.ndarray], cfg: Config, window: int = 3, seed: int | None = None,
                    log=print) -> list[np.ndarray]:
    clf = TemporalClassifier(train_temporal(seqs, actives, labels, cfg, seed=seed))
    cidx = {c: i for i, c in enumerate(clf.classes)}
    out, moved, shift = [], 0, []
    for f, a, g, sc in zip(seqs, actives, labels, speed_costs):
        n = len(f)
        s0, e0 = _active_span(a)
        cands = [(s, e) for s in range(max(0, s0 - window), min(n - 2, s0 + window) + 1)
                 for e in range(max(s + 2, e0 - window), min(n, e0 + window) + 1)]
        lp = clf.log_probabilities_batch([f[max(0, s - MARGIN_STEPS):min(n, e + MARGIN_STEPS)] for s, e in cands])
        score = [lp[k, cidx[g]] - (sc[s] if s > 0 else 0.0) - (sc[e] if e < n else 0.0)
                 for k, (s, e) in enumerate(cands)]
        s, e = cands[int(np.argmax(score))]
        na = np.zeros(n, bool)
        na[s:e] = True
        moved += (s, e) != (s0, e0)
        shift += [abs(s - s0), abs(e - e0)]
        out.append(na)
    log(f"  re-alignment: {moved}/{len(seqs)} spans moved, mean edge shift {np.mean(shift):.2f} steps")
    return out
