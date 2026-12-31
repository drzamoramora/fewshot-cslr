"""Few-shot classification of isolated signs from V-JEPA clip embeddings."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np


def l2n(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + 1e-8)


@dataclass
class Prediction:
    label: str
    score: float  # cosine similarity


class PrototypeClassifier:
    """Nearest-class-mean on L2-normalised, mean-centred embeddings (cosine similarity).

    Centering removes the large component shared by every LESCO video (same studio,
    background, signer framing) so the remaining direction encodes the sign itself.
    """

    def __init__(self, center: bool = True):
        self.center = center
        self.mean_: np.ndarray | None = None
        self.labels_: list[str] = []
        self.protos_: np.ndarray | None = None

    def _prep(self, x: np.ndarray) -> np.ndarray:
        x = np.atleast_2d(x).astype(np.float32)
        if self.center and self.mean_ is not None:
            x = x - self.mean_
        return l2n(x)

    def fit(self, emb: np.ndarray, labels: list[str]) -> "PrototypeClassifier":
        emb = emb.astype(np.float32)
        self.mean_ = emb.mean(0, keepdims=True) if self.center else None
        z = self._prep(emb)
        groups = defaultdict(list)
        for v, y in zip(z, labels):
            groups[y].append(v)
        self.labels_ = sorted(groups)
        self.protos_ = l2n(np.stack([np.mean(groups[y], 0) for y in self.labels_]))
        return self

    def scores(self, emb: np.ndarray) -> np.ndarray:
        """Cosine similarity of each embedding to each class prototype: [N, K]."""
        return self._prep(emb) @ self.protos_.T

    def predict(self, emb: np.ndarray, top_k: int = 3) -> list[list[Prediction]]:
        s = self.scores(emb)
        order = np.argsort(-s, axis=1)[:, :top_k]
        return [[Prediction(self.labels_[j], float(s[i, j])) for j in row]
                for i, row in enumerate(order)]

    def probabilities(self, emb: np.ndarray, temperature: float = 0.05) -> np.ndarray:
        s = self.scores(emb) / temperature
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        return p / p.sum(1, keepdims=True)


def leave_one_out(emb: np.ndarray, labels: list[str], center: bool = True) -> dict:
    """Hold out each video in turn, build prototypes from the rest, classify it."""
    labels = list(labels)
    top1 = top3 = 0
    per_class = defaultdict(lambda: [0, 0])
    confusions = []
    for i in range(len(labels)):
        keep = [j for j in range(len(labels)) if j != i]
        clf = PrototypeClassifier(center).fit(emb[keep], [labels[j] for j in keep])
        preds = clf.predict(emb[i:i + 1], top_k=3)[0]
        names = [p.label for p in preds]
        hit1 = names[0] == labels[i]
        top1 += hit1
        top3 += labels[i] in names
        per_class[labels[i]][0] += hit1
        per_class[labels[i]][1] += 1
        if not hit1:
            confusions.append((labels[i], names[0], preds[0].score))
    n = len(labels)
    return {
        "n": n,
        "top1": top1 / n,
        "top3": top3 / n,
        "per_class": {k: v[0] / v[1] for k, v in sorted(per_class.items())},
        "confusions": confusions,
    }
