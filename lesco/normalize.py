"""Signer normalisation.

Each dictionary video is an independent example; videos come from a few signers (different
clothes, background, camera), sometimes the same person for several examples of a sign. V-JEPA features carry that appearance, so the same sign by
two signers can be further apart than two signs by one signer. We cluster the videos by
appearance (mean of all V-JEPA tokens; label-free) into signers and subtract each
signer's mean feature. What remains is mostly the sign itself.

A new video is assigned to the nearest signer cluster. Long videos (sentences) can be
normalised by their own temporal mean instead (``sentence_norm = "self"``).
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans


def l2n(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


class SignerNormalizer:
    def __init__(self, bank: dict, n_signers: int = 3, seed: int = 0):
        app = l2n(np.asarray(bank["appearance"], dtype=np.float32))
        km = KMeans(n_signers, n_init=10, random_state=seed).fit(app)
        self.centroids = l2n(km.cluster_centers_.astype(np.float32))
        self.assign = km.labels_
        clip = np.asarray(bank["clip_emb"], dtype=np.float32)
        self.clip_mean = np.stack([clip[self.assign == c].mean(0) for c in range(n_signers)])
        seq = [np.asarray(f, dtype=np.float32) for f in bank["seq_feats"]]
        self.seq_mean = np.stack([
            np.concatenate([f for f, a in zip(seq, self.assign) if a == c]).mean(0)
            for c in range(n_signers)])

    def signer_of(self, appearance: np.ndarray) -> int:
        return int(np.argmax(self.centroids @ l2n(np.asarray(appearance, dtype=np.float32))))

    def clip(self, emb: np.ndarray, appearance: np.ndarray) -> np.ndarray:
        return emb - self.clip_mean[self.signer_of(appearance)]

    def seq(self, feats: np.ndarray, appearance: np.ndarray, mode: str = "signer") -> np.ndarray:
        feats = np.asarray(feats, dtype=np.float32)
        if mode == "self":
            return feats - feats.mean(0, keepdims=True)
        return feats - self.seq_mean[self.signer_of(appearance)]

    # ---- whole bank ----------------------------------------------------------
    def bank_clip(self, bank: dict) -> np.ndarray:
        clip = np.asarray(bank["clip_emb"], dtype=np.float32)
        return clip - self.clip_mean[self.assign]

    def bank_seqs(self, bank: dict) -> list[np.ndarray]:
        return [np.asarray(f, dtype=np.float32) - self.seq_mean[c]
                for f, c in zip(bank["seq_feats"], self.assign)]
