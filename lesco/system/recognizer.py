"""Sign recogniser loaded from a trained run (landmark features only).

Two tasks, one model:

* ``transcribe``  continuous signing -> sequence of signs with times. This is the research
  pipeline (lesco.pipeline.Recognizer): BiLSTM segmenter, temporal-classifier and DTW
  verifiers, duration prior, agreement and possessive rules.
* ``search``      one sign -> the most similar dictionary signs. The score fuses the
  temporal classifier and subsequence DTW against every dictionary example; the weight
  was chosen by cross-validation when the run was trained. Every candidate comes with the
  nearest dictionary example (the video to show). Below the run's rejection threshold
  the result is marked ``rejected`` (not shown as a recognised sign).
"""
from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch

from ..classifier import PrototypeClassifier
from ..config import Config
from ..pipeline import DTWScorer, Recognizer, active_mean, dedup, gloss_text, softmax_neg
from ..probe import prep, subsequence_dtw
from ..segmenter import load_segmenter
from ..temporal import TemporalClassifier, _active_span
from .features import Featurizer, extract_video, step_active, step_times

PATH_FIELDS = {f.name for f in fields(Config) if f.type in ("Path", Path)}


def config_to_dict(cfg: Config) -> dict:
    """Settings without machine-specific paths (paths come from the checkout)."""
    return {f.name: getattr(cfg, f.name) for f in fields(Config) if f.name not in PATH_FIELDS}


def config_from_dict(d: dict) -> Config:
    known = {f.name for f in fields(Config)}
    return Config(**{k: v for k, v in d.items() if k in known and k not in PATH_FIELDS})


class NearestDTW(DTWScorer):
    """DTW scorer that also reports which dictionary example matched best."""

    def __init__(self, bank_seqs, actives, labels, classes, tau: float | None = None):
        if tau is None:
            super().__init__(bank_seqs, actives, labels, classes)
            return
        from ..pipeline import active_part
        self.queries = [prep(active_part(f, a)) for f, a in zip(bank_seqs, actives)]
        self.labels, self.classes = labels, classes
        self.idx = {c: i for i, c in enumerate(classes)}
        self.tau, self.loo_acc = float(tau), None

    def example_costs(self, x: np.ndarray) -> np.ndarray:
        x = prep(x)
        out = np.empty(len(self.queries), np.float32)
        for i, q in enumerate(self.queries):
            out[i] = float((1 - q @ x.T).min(1).mean()) if len(x) < 2 else subsequence_dtw(q, x)[0]
        return out

    def nearest(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(class probabilities [K], index of the best example of each class [K])."""
        c = self.example_costs(x)
        costs = np.full(len(self.classes), np.inf, np.float32)
        best = np.full(len(self.classes), -1, int)
        for i, lab in enumerate(self.labels):
            j = self.idx[lab]
            if c[i] < costs[j]:
                costs[j], best[j] = c[i], i
        return softmax_neg(costs, self.tau), best


class SignRecognizer(Recognizer):
    def __init__(self, run_dir: str | Path):
        self.run_dir = Path(run_dir)
        self.info = json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))
        self.cfg = cfg = config_from_dict(self.info["config"])
        load = lambda name: torch.load(self.run_dir / name, map_location="cpu", weights_only=False)
        self.featurizer = Featurizer.from_state(load("featurizer.pt"))
        self.bank = bank = load("bank.pt")
        self.models, self.meta = load_segmenter(self.run_dir / "segmenter.pt")
        self.classes = self.meta["classes"]
        self.labels = self.classes[1:]
        self.bank_seqs = [self.featurizer(h) for h in bank["raw"]]
        actives = bank["actives"]
        self.clf = PrototypeClassifier(center=False).fit(active_mean(self.bank_seqs, actives), bank["labels"])
        self.temporal = TemporalClassifier(load("sign_classifier.pt"))
        assert self.temporal.classes == self.labels == self.clf.labels_
        self.dtw = NearestDTW(self.bank_seqs, actives, bank["labels"], self.labels, tau=self.info.get("dtw_tau"))
        step = 2.0 / cfg.target_fps
        durs: dict[str, list[float]] = {}
        for lab, a in zip(bank["labels"], actives):
            durs.setdefault(lab, []).append(max(int(a.sum()), 1) * step)
        self.durations = {k: float(np.median(v)) for k, v in durs.items()}
        iso = self.info.get("isolated", {})
        self.iso_weight = float(iso.get("weight", 0.5))
        self.reject_threshold = float(iso.get("reject_threshold", 0.0))
        self.examples = {lab: [i for i, l in enumerate(bank["labels"]) if l == lab] for lab in self.labels}

    # ------------------------------------------------------------ features
    def features(self, landmarks: dict) -> tuple[np.ndarray, np.ndarray]:
        """Landmarks {"hands", "pose", "times"} -> (standardised step features, step times)."""
        return self.featurizer(self.featurizer.raw(landmarks)), step_times(np.asarray(landmarks["times"]))

    # -------------------------------------------------------------- search
    def search(self, feats: np.ndarray, top_k: int = 3, active: np.ndarray | None = None) -> dict:
        """The most similar dictionary signs for one sign ([steps, D] features)."""
        if active is not None and active.any():
            s, e = _active_span(active)
            feats = feats[s:e]
        pt = self.temporal.probabilities(feats)
        pd, best = self.dtw.nearest(feats)
        w = self.iso_weight
        p = w * pt + (1 - w) * pd
        order = np.argsort(-p)[:top_k]
        cands = [{"label": self.labels[j], "score": float(p[j]), "temporal": float(pt[j]),
                  "dtw": float(pd[j]), "example": int(best[j])} for j in order]
        return {"candidates": cands, "rejected": bool(p[order[0]] < self.reject_threshold),
                "threshold": self.reject_threshold}

    # ---------------------------------------------------------- transcribe
    def transcribe_steps(self, feats: np.ndarray, times: np.ndarray, top_k: int = 3) -> list[dict]:
        segs, _ = self.transcribe_features(feats, times, top_k=top_k)
        out = []
        for s in segs:
            m = (times >= s.start - self.cfg.dtw_margin) & (times < s.end + self.cfg.dtw_margin)
            _, best = self.dtw.nearest(feats[m] if m.sum() >= 2 else feats)
            out.append({"label": s.final_label, "status": s.status, "confidence": float(s.final_conf),
                        "start": float(s.start), "end": float(s.end), "note": s.note,
                        "candidates": [{"label": l, "score": float(p), "example": int(best[self.labels.index(l)])}
                                       for l, p in (s.candidates or [])]})
        return out

    def analyze_video(self, path: str | Path, top_k: int = 3) -> dict:
        """Whole pipeline on a video file: signs over time + the video as one sign."""
        import time
        t0 = time.time()
        lm = extract_video(path, self.cfg)
        feats, times = self.features(lm)
        segments = self.transcribe_steps(feats, times, top_k)
        confirmed = dedup([s["label"] for s in segments if s["status"] == "confirmed"])
        return {"duration": lm["duration"], "segments": segments, "glosses": confirmed,
                "text": " ".join(s["label"].upper() if s["status"] == "confirmed" else f"({s['label']}?)"
                                 for s in segments) or "(none)",
                "as_one_sign": self.search(feats, top_k, step_active(lm["active"])),
                "landmarks": lm["display"], "seconds": round(time.time() - t0, 2)}

    def summary(self) -> dict:
        return {"run": self.run_dir.name, "features": self.info.get("features"),
                "created": self.info.get("created"), "n_signs": len(self.labels),
                "n_examples": len(self.bank["labels"]), "metrics": self.info.get("metrics", {}),
                "isolated_weight": self.iso_weight, "reject_threshold": self.reject_threshold,
                "live": self.info.get("live", {})}


__all__ = ["SignRecognizer", "config_to_dict", "config_from_dict", "gloss_text"]
