"""Sequence-level metrics comparing predicted gloss sequences with references."""
from __future__ import annotations

import json
from pathlib import Path

from .features import nfc


def load_glosses(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {nfc(k): v for k, v in raw.items() if not k.startswith("_")}


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


def compare(ref: list[str], hyp: list[str]) -> dict:
    rs, hs = set(ref), set(hyp)
    tp = len(rs & hs)
    return {
        "errors": edit_distance(ref, hyp),
        "ref_len": len(ref),
        "tp": tp,
        "precision": tp / len(hs) if hs else 0.0,
        "recall": tp / len(rs) if rs else 0.0,
    }


def summarize(rows: list[dict]) -> dict:
    """Corpus-level sign error rate (like WER) and micro precision/recall over sign sets."""
    if not rows:
        return {}
    errors = sum(r["errors"] for r in rows)
    ref_len = sum(r["ref_len"] for r in rows)
    tp = sum(r["tp"] for r in rows)
    n_hyp = sum(len(set(r["hyp"])) for r in rows)
    n_ref = sum(len(set(r["ref"])) for r in rows)
    p = tp / n_hyp if n_hyp else 0.0
    r = tp / n_ref if n_ref else 0.0
    ser = errors / max(ref_len, 1)
    exact = sum(list(x["hyp"]) == list(x["ref"]) for x in rows)
    return {"sentences": len(rows), "SER": ser, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "sign_acc": 1.0 - ser,                   # (N - S - D - I) / N, like ASR word accuracy
            "sentence_acc": exact / len(rows)}       # whole sentence exactly right
