"""Training-free probe: do V-JEPA features of a sentence *contain* the dictionary signs?

For every dictionary sign we align its dense feature sequence (active part only) to the
sentence's dense feature sequence with subsequence DTW, which finds the best-matching
time span anywhere in the sentence while allowing 0.5x–2x speed changes. No window size,
no learned parameters: if the reference signs of a sentence get the lowest alignment cost
among the 39 classes, the JEPA representation carries enough motion / hand-shape
information to spot signs in continuous signing.

Features are signer-normalised (see ``normalize.py``) and L2-normalised before
comparison, so the match is driven by hand shape / location / movement rather than by
who is signing.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def prep(feats: np.ndarray) -> np.ndarray:
    x = feats.astype(np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def subsequence_dtw(q: np.ndarray, x: np.ndarray) -> tuple[float, int, int]:
    """Best alignment of query q [m,D] inside x [n,D] (both L2-normalised).

    Step pattern: from (i-1, j-1), (i-1, j) or (i-1, j-2) — every query step is consumed
    exactly once, so the cost normalised by m is comparable across queries.
    Returns (normalised cost, start step, end step) in x.
    """
    m, n = len(q), len(x)
    C = 1.0 - q @ x.T                     # cosine distance [m, n]
    D = C[0].copy()
    S = np.arange(n)                       # start index of the best path ending at (i, j)
    inf = np.float32(np.inf)
    for i in range(1, m):
        diag = np.concatenate([[inf], D[:-1]])
        skip = np.concatenate([[inf, inf], D[:-2]]) if n > 1 else np.full(n, inf)
        stay = D
        cand = np.stack([diag, stay, skip])
        arg = cand.argmin(0)
        best = cand[arg, np.arange(n)]
        s_diag = np.concatenate([[0], S[:-1]])
        s_skip = np.concatenate([[0, 0], S[:-2]]) if n > 1 else S
        S = np.choose(arg, [s_diag, S, s_skip])
        D = C[i] + best
    end = int(D.argmin())
    return float(D[end] / m), int(S[end]), end


@dataclass
class Match:
    label: str
    cost: float
    start: float
    end: float


def probe_sentence(sent_feats: np.ndarray, sent_times: np.ndarray, bank: dict,
                   bank_seqs: list[np.ndarray], min_steps: int = 3) -> list[Match]:
    """Best subsequence-DTW match of every dictionary class in a sentence, sorted by cost.

    ``sent_feats`` and ``bank_seqs`` must already be signer-normalised.
    """
    x = prep(sent_feats)
    step = float(np.median(np.diff(sent_times))) if len(sent_times) > 1 else 0.13
    best: dict[str, Match] = {}
    for label, f, act in zip(bank["labels"], bank_seqs, bank["seq_active"]):
        q_all = prep(f)
        q = q_all[act] if act.sum() >= min_steps else q_all
        cost, s, e = subsequence_dtw(q, x)
        if label not in best or cost < best[label].cost:
            best[label] = Match(label, cost, float(sent_times[s]), float(sent_times[e]) + step)
    return sorted(best.values(), key=lambda m: m.cost)


def rank_metrics(ranking: list[Match], ref: list[str]) -> dict:
    order = [m.label for m in ranking]
    ranks = [order.index(r) + 1 for r in set(ref) if r in order]
    k = len(set(ref))
    top_k = set(order[:k])
    return {
        "ranks": dict(zip([r for r in set(ref) if r in order], ranks)),
        "mrr": float(np.mean([1 / r for r in ranks])) if ranks else 0.0,
        "mean_rank": float(np.mean(ranks)) if ranks else float("nan"),
        "recall@k": len(top_k & set(ref)) / k if k else 0.0,  # k = number of reference signs
        "recall@5": len(set(order[:5]) & set(ref)) / k if k else 0.0,
        "recall@10": len(set(order[:10]) & set(ref)) / k if k else 0.0,
    }
