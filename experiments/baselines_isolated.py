"""Isolated-sign baselines on exactly the served system's inputs and folds (Phase A).

Same data as ``python -m lesco.system train``:
  * landmark-only dictionary bank (lesco/system/features.py, features hands+zones+2h);
  * stratified 3-fold by video (one example per class held out), 5 repetitions, fold seeds
    100-104 (identical folds to lesco/system/train.py and experiments/isolated_cv.py).

Methods:
  temporal     the served temporal classifier (conv + BiGRU + attention), for reference;
  extratrees   Extra Trees (500 trees) on mean + std of the active steps (the E21 / CONTIE
               2022 style classifier, on the system features);
  extratrees_wrist  Extra Trees on the E21 wrist-relative hand coordinates (stats);
  spoter       a SPOTER-like pose transformer: linear embedding, learned positions, class
               token, 2 transformer encoder layers (d=128, 4 heads), trained with the same
               augmentation and schedule as the temporal classifier.

Output: artifacts/baselines_isolated/{results.json, run.log, predictions.npz}
Usage: .venv/bin/python experiments/baselines_isolated.py [--repeats 5] [--methods ...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.system.features import DEFAULT_FEATURES, Featurizer, build_bank, system_config  # noqa: E402
from lesco.temporal import TemporalClassifier, _active_span, _augment, _batch, train_temporal  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--methods", nargs="+", default=["temporal", "extratrees", "extratrees_wrist", "spoter"])
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)

cfg = system_config()
out_dir = cfg.artifacts_dir / "baselines_isolated"
out_dir.mkdir(parents=True, exist_ok=True)
log_f = open(out_dir / "run.log", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_f.write(s + "\n")
    log_f.flush()


bank = build_bank(cfg, log=lambda *a: None)
fz = Featurizer.from_config(cfg).fit(bank["raw"], bank["actives"])
seqs = [fz(r) for r in bank["raw"]]
acts = [np.asarray(a, bool) for a in bank["actives"]]
labels = list(bank["labels"])
classes = sorted(set(labels))
K, N = len(classes), len(labels)
y = np.array([classes.index(l) for l in labels])


def stats(f, a):
    x = f[a] if a.sum() >= 2 else f
    return np.concatenate([x.mean(0), x.std(0)])


X_stats = np.stack([stats(f, a) for f, a in zip(seqs, acts)])


def wrist_stats() -> np.ndarray:
    """E21 features: per hand, 20 landmarks relative to the wrist, mean + std over the sign."""
    from lesco.hands import load_hands_cache
    hc = load_hands_cache(cfg)["videos"]
    rows = []
    for k in bank["keys"]:
        h = np.nan_to_num(np.asarray(hc[k]["hands"], np.float32))      # [T, 2, 21, 3]
        rel = (h[:, :, 1:, :2] - h[:, :, :1, :2]).reshape(len(h), -1)
        rows.append(np.concatenate([rel.mean(0), rel.std(0)]))
    return np.stack(rows)


class Spoter(nn.Module):
    def __init__(self, in_dim, n_classes, d=128, layers=2, heads=4, max_len=256, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
        self.pos = nn.Parameter(torch.randn(1, max_len + 1, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x, m):
        h = self.inp(x)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1)
        h = h + self.pos[:, :h.shape[1]]
        pad = torch.cat([torch.zeros(len(m), 1, dtype=torch.bool), ~m], 1)
        return self.out(self.enc(h, src_key_padding_mask=pad)[:, 0])


def train_spoter(tr, seed, epochs=60):
    stacked = np.concatenate([seqs[i][acts[i]] if acts[i].sum() >= 2 else seqs[i] for i in tr])
    mean, std = stacked.mean(0), stacked.std(0) + 1e-3
    data = {i: ((seqs[i] - mean) / std).astype(np.float32) for i in tr}
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = Spoter(seqs[0].shape[1], K)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * 4)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(np.repeat(tr, 4))
        for b in np.array_split(order, 4):
            x, m = _batch([_augment(data[i], acts[i], rng) for i in b])
            loss = F.cross_entropy(model(x, m), torch.from_numpy(y[b]), label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return model, mean, std


@torch.no_grad()
def spoter_probs(model, mean, std, i):
    s, e = _active_span(acts[i])
    xb, m = _batch([((seqs[i][s:e] - mean) / std).astype(np.float32)])
    return torch.softmax(model(xb, m), -1)[0].numpy()


def predict(method, tr, te, seed):
    if method == "temporal":
        clf = TemporalClassifier(train_temporal([seqs[i] for i in tr], [acts[i] for i in tr],
                                                [labels[i] for i in tr], cfg, seed=seed))
        order = [clf.classes.index(c) for c in classes]
        return np.stack([clf.probabilities(seqs[i][slice(*_active_span(acts[i]))])[order] for i in te])
    if method.startswith("extratrees"):
        from sklearn.ensemble import ExtraTreesClassifier
        X = X_stats if method == "extratrees" else X_wrist
        et = ExtraTreesClassifier(500, random_state=seed, n_jobs=args.threads).fit(X[tr], y[tr])
        P = np.zeros((len(te), K))
        P[:, et.classes_] = et.predict_proba(X[te])
        return P
    if method == "spoter":
        model, mean, std = train_spoter(tr, seed)
        return np.stack([spoter_probs(model, mean, std, i) for i in te])
    raise ValueError(method)


def macro_f1(pred):
    f = []
    for k in range(K):
        tp = np.sum((pred == k) & (y == k))
        p, r = tp / max(np.sum(pred == k), 1), tp / max(np.sum(y == k), 1)
        f.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f))


if "extratrees_wrist" in args.methods:
    X_wrist = wrist_stats()
log(f"{N} videos, {K} classes, features {DEFAULT_FEATURES}, dim {seqs[0].shape[1]}; stratified 3-fold x {args.repeats}")
results, preds = {}, {}
for method in args.methods:
    t0 = time.time()
    P = np.zeros((args.repeats, N, K), np.float32)
    for r in range(args.repeats):
        fold = np.empty(N, int)
        rng = np.random.RandomState(100 + r)
        for c in range(K):
            idx = np.flatnonzero(y == c)
            fold[rng.permutation(idx)] = np.arange(len(idx)) % 3
        for k in range(3):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            P[r, te] = predict(method, tr, te, cfg.seed + 10 * r + k)
    reps = [{"top1": float(np.mean(P[r].argmax(1) == y)),
             "top3": float(np.mean([y[i] in np.argsort(-P[r, i])[:3] for i in range(N)])),
             "macro_f1": macro_f1(P[r].argmax(1))} for r in range(args.repeats)]
    agg = {k: (float(np.mean([x[k] for x in reps])), float(np.std([x[k] for x in reps]))) for k in reps[0]}
    results[method] = {"repetitions": reps, "mean_std": agg, "seconds": time.time() - t0}
    preds[method] = P
    log(f"{method:18s} top-1 {agg['top1'][0]:.3f}±{agg['top1'][1]:.3f}  top-3 {agg['top3'][0]:.3f}±{agg['top3'][1]:.3f}  "
        f"macro-F1 {agg['macro_f1'][0]:.3f}±{agg['macro_f1'][1]:.3f}  ({time.time() - t0:.0f}s)")
(out_dir / "results.json").write_text(json.dumps(results, indent=1))
np.savez_compressed(out_dir / "predictions.npz", y=y, classes=np.array(classes), **preds)

# paired bootstrap over videos (per-video correctness averaged over repetitions)
B, rs = 10000, np.random.RandomState(0)
corr = {m: (preds[m].argmax(2) == y[None]).mean(0) for m in preds}
ref = "temporal" if "temporal" in corr else None
if ref:
    for m in corr:
        if m == ref:
            continue
        d = corr[m] - corr[ref]
        bs = np.array([d[rs.randint(0, N, N)].mean() for _ in range(B)])
        log(f"  {m} - {ref}: top-1 {d.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
