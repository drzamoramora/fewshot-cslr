"""Re-implementation of the 2022 CONTIE baseline (MediaPipe landmarks per video +
Extra Trees / 1-NN Manhattan) on the same 117 dictionary videos, under several
evaluation protocols, to explain why it reported ~88-92 % while E8/E20 report ~0.51.

Protocols:
  strat3   repeated stratified 3-fold by video (E8 protocol; cross-signer per class)
  loo      leave-one-video-out
  frames   frames as samples, random 3-fold over frames (same video in train and test)
  aug      each video augmented 10x (jitter, scale, shift, time-warp) BEFORE a
           stratified 3-fold over all copies (copies of the test video leak into train)

Rerun: .venv/bin/python experiments/replicate_2022.py
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesco.config import Config
from lesco.features import list_sign_items

N_FRAMES = 20
cfg = Config()
cache = torch.load(cfg.artifacts_dir / "hands.pt", weights_only=False)["videos"]
items = list_sign_items(cfg)
labels = np.array([it[0] for it in items])
raw = [cache[it[4]] for it in items]


def frame_feats(r, mode):
    """[T, D] per-frame features. raw: image coords of both hands (+ pose upper body);
    wrist: hand points relative to their wrist (shape only)."""
    h = np.nan_to_num(r["hands"][..., :2].astype(np.float32))          # [T, 2, 21, 2]
    if mode == "wrist":
        h = h - h[:, :, :1]
        return h.reshape(len(h), -1)
    pose = np.nan_to_num(r["pose"][:, :25, :2])                         # upper body
    return np.concatenate([h.reshape(len(h), -1), pose.reshape(len(pose), -1)], 1)


def resample(x, n=N_FRAMES):
    idx = np.linspace(0, len(x) - 1, n).round().astype(int)
    return x[idx]


def video_feats(mode, agg):
    out = []
    for r in raw:
        f = frame_feats(r, mode)
        out.append(resample(f).ravel() if agg == "seq" else np.concatenate([f.mean(0), f.std(0)]))
    return np.stack(out)


def classifiers():
    return {"ExtraTrees": lambda: ExtraTreesClassifier(500, random_state=0, n_jobs=-1),
            "1-NN L1": lambda: KNeighborsClassifier(1, metric="manhattan")}


def acc(make, X, y, splits):
    ok = n = 0
    for tr, te in splits:
        m = make().fit(X[tr], y[tr])
        ok += (m.predict(X[te]) == y[te]).sum()
        n += len(te)
    return ok / n


def strat3(y, reps=5):
    for r in range(reps):
        yield from StratifiedKFold(3, shuffle=True, random_state=100 + r).split(np.zeros(len(y)), y)


def loo(y):
    for i in range(len(y)):
        yield np.delete(np.arange(len(y)), i), np.array([i])


def augment(x, rng):
    """x: [T, D] coordinates. Jitter, scale, shift and time-warp."""
    T = len(x)
    warp = np.clip(np.sort(rng.uniform(0, T - 1, T)), 0, T - 1).round().astype(int)
    x = x[warp] * rng.uniform(0.9, 1.1) + rng.normal(0, 0.02)
    return x + rng.normal(0, 0.005, x.shape)


def main():
    print(f"{len(labels)} videos, {len(set(labels))} classes, chance {1/len(set(labels)):.3f}\n")
    rows = []
    for mode in ["raw", "wrist"]:
        for agg in ["seq", "stats"]:
            X = video_feats(mode, agg)
            for name, make in classifiers().items():
                a = acc(make, X, labels, list(strat3(labels)))
                b = acc(make, X, labels, list(loo(labels)))
                rows.append((f"{mode}/{agg}", name, a, b))
                print(f"{mode:5s}/{agg:5s} {name:10s}  strat3 {a:.3f}   loo {b:.3f}", flush=True)

    # frame-level split (frames of one video on both sides), majority vote not used
    print("\nLeaky protocols (raw coordinates):")
    F = [frame_feats(r, "raw") for r in raw]
    Xf = np.concatenate(F)
    yf = np.concatenate([[l] * len(f) for l, f in zip(labels, F)])
    for name, make in classifiers().items():
        a = acc(make, Xf, yf, list(StratifiedKFold(3, shuffle=True, random_state=0).split(Xf, yf)))
        print(f"frames  {name:10s}  frame accuracy {a:.3f}", flush=True)

    # augmentation before the split
    rng = np.random.default_rng(0)
    Xa, ya = [], []
    for f, l in zip(F, labels):
        for k in range(10):
            Xa.append(resample(augment(f, rng) if k else f).ravel())
            ya.append(l)
    Xa, ya = np.stack(Xa), np.array(ya)
    for name, make in classifiers().items():
        a = acc(make, Xa, ya, list(StratifiedKFold(3, shuffle=True, random_state=0).split(Xa, ya)))
        print(f"aug x10 {name:10s}  accuracy {a:.3f}", flush=True)


if __name__ == "__main__":
    main()
