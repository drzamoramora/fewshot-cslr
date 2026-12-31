"""Temporal sign classifier: a whole sign as a movement over time, not a mean vector.

The prototype classifier averages a sign into one vector, so a hand that circles
(``ellos``) and one that points (``ahi``) look alike. This model reads the sequence of
steps (V-JEPA + hand features) with temporal convolutions and a bidirectional GRU, and
pools it with learned attention, so *how* the hands move is part of the decision.

Training data are the dictionary examples (active part), augmented the way segments
look inside sentences: time-stretch, loose / tight boundaries, noise, feature dropout.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Config


class TemporalSignNet(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 128, dropout: float = 0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(dropout), nn.Linear(in_dim, hidden), nn.GELU())
        self.conv = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d) for d in (1, 2)])
        self.gru = nn.GRU(hidden, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        for conv in self.conv:
            h = h + F.gelu(conv(h.transpose(1, 2)).transpose(1, 2))
        h, _ = self.gru(h)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4)
        w = torch.softmax(a, dim=1).unsqueeze(-1)
        return self.out((w * h).sum(1))


class SpoterNet(nn.Module):
    """SPOTER-like pose transformer (Bohacek & Hruz, 2022): linear embedding, learned
    positions, a class token and a small pre-norm transformer encoder (E22, E25)."""
    max_len = 256

    def __init__(self, in_dim: int, n_classes: int, d: int = 128, layers: int = 2, heads: int = 4,
                 dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d))
        self.pos = nn.Parameter(torch.randn(1, self.max_len + 1, d) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Dropout(dropout), nn.Linear(d, n_classes))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], 1)
        h = h + self.pos[:, :h.shape[1]]
        pad = torch.cat([torch.zeros(len(mask), 1, dtype=torch.bool), ~mask], 1)
        return self.out(self.enc(h, src_key_padding_mask=pad)[:, 0])


ARCHS = {"gru": (TemporalSignNet, 2e-3), "spoter": (SpoterNet, 1e-3)}   # network, peak learning rate


def _stretch(x: np.ndarray, f: float) -> np.ndarray:
    n = max(2, int(round(len(x) * f)))
    src = np.linspace(0, len(x) - 1, n)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, len(x) - 1)
    w = (src - i0)[:, None]
    return (1 - w) * x[i0] + w * x[i1]


def _active_span(a: np.ndarray) -> tuple[int, int]:
    idx = np.flatnonzero(a)
    return (int(idx[0]), int(idx[-1]) + 1) if len(idx) >= 2 else (0, len(a))


def _augment(f: np.ndarray, a: np.ndarray, rng: np.random.RandomState, jitter=None) -> np.ndarray:
    if jitter is not None:                                       # sign done higher / lower
        f = jitter(f, rng)
    s, e = _active_span(a)
    s = int(np.clip(s + rng.randint(-3, 3), 0, len(f) - 2))     # loose or tight boundaries
    e = int(np.clip(e + rng.randint(-2, 4), s + 2, len(f)))
    x = _stretch(f[s:e], rng.uniform(0.7, 1.4))
    x = x + rng.normal(0, 0.1, x.shape)
    drop = rng.rand(x.shape[1]) < 0.1
    x[:, drop] = 0.0
    return x.astype(np.float32)


def _batch(seqs: list[np.ndarray], max_len: int | None = None):
    if max_len is not None:                                      # resample overly long windows
        seqs = [_stretch(s, max_len / len(s)).astype(np.float32) if len(s) > max_len else s for s in seqs]
    L = max(len(s) for s in seqs)
    x = np.zeros((len(seqs), L, seqs[0].shape[1]), np.float32)
    m = np.zeros((len(seqs), L), bool)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = s
        m[i, :len(s)] = True
    return torch.from_numpy(x), torch.from_numpy(m)


def train_temporal(seqs: list[np.ndarray], actives: list[np.ndarray], labels: list[str], cfg: Config,
                   epochs: int = 60, seed: int | None = None, loc_aug: dict | None = None,
                   arch: str | None = None, max_batch: int | None = None) -> dict:
    classes = sorted(set(labels))
    y = np.array([classes.index(l) for l in labels])
    stacked = np.concatenate([f[a] if a.sum() >= 2 else f for f, a in zip(seqs, actives)])
    mean, std = stacked.mean(0), stacked.std(0) + 1e-3
    data = [((f - mean) / std).astype(np.float32) for f in seqs]
    seed = cfg.seed if seed is None else seed
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    jitter = None
    if loc_aug is not None:
        from .hands import LocationJitter
        jitter = LocationJitter(loc_aug, mean, std)
    arch = arch or getattr(cfg, "verifier_arch", "gru")
    net, lr = ARCHS[arch]
    model = net(data[0].shape[1], len(classes))
    max_len = getattr(net, "max_len", None)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    n = len(data)
    # 4 batches per epoch (small dictionaries); max_batch caps the batch size for large training sets
    nb = 4 if max_batch is None else max(4, int(np.ceil(4 * n / max_batch)))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb)
    for _ in range(epochs):
        model.train()
        order = rng.permutation(np.repeat(np.arange(n), 4))      # 4 augmented views per example
        for b in np.array_split(order, nb):
            x, m = _batch([_augment(data[i], actives[i], rng, jitter) for i in b], max_len)
            loss = F.cross_entropy(model(x, m), torch.from_numpy(y[b]), label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    model.eval()
    return {"state_dict": model.state_dict(), "classes": classes, "in_dim": data[0].shape[1], "arch": arch,
            "mean": mean.astype(np.float32), "std": std.astype(np.float32)}


class TemporalClassifier:
    def __init__(self, ckpt: dict):
        self.ck = ckpt
        self.classes = ckpt["classes"]
        net = ARCHS[ckpt.get("arch", "gru")][0]
        self.max_len = getattr(net, "max_len", None)
        self.model = net(ckpt["in_dim"], len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def probabilities(self, feats: np.ndarray) -> np.ndarray:
        x = ((feats - self.ck["mean"]) / self.ck["std"]).astype(np.float32)
        xb, m = _batch([x], self.max_len)
        return torch.softmax(self.model(xb, m), -1)[0].numpy()

    @torch.no_grad()
    def log_probabilities_batch(self, windows: list[np.ndarray], chunk: int = 512) -> np.ndarray:
        """log p(class | window) for many windows at once: [len(windows), n_classes]."""
        out = []
        for i in range(0, len(windows), chunk):
            xs = [((w - self.ck["mean"]) / self.ck["std"]).astype(np.float32) for w in windows[i:i + chunk]]
            xb, m = _batch(xs, self.max_len)
            out.append(torch.log_softmax(self.model(xb, m), -1).numpy())
        return np.concatenate(out) if out else np.zeros((0, len(self.classes)), np.float32)


def crossval_temporal(seqs, actives, labels, cfg: Config, epochs: int = 60, loc_aug: dict | None = None) -> dict:
    """Each video is classified by a model trained without it: fold k holds out the k-th
    example of every class (3 folds), so every video is tested once."""
    from collections import defaultdict
    rank = defaultdict(int)
    fold = []
    for l in labels:
        fold.append(rank[l] % 3)
        rank[l] += 1
    fold = np.array(fold)
    top1 = top3 = 0
    per_class = defaultdict(lambda: [0, 0])
    confusions = []
    for k in range(3):
        tr = np.flatnonzero(fold != k)
        ck = train_temporal([seqs[i] for i in tr], [actives[i] for i in tr], [labels[i] for i in tr], cfg, epochs,
                            loc_aug=loc_aug)
        clf = TemporalClassifier(ck)
        for i in np.flatnonzero(fold == k):
            s, e = _active_span(actives[i])
            p = clf.probabilities(seqs[i][s:e])
            order = [clf.classes[j] for j in np.argsort(-p)[:3]]
            top1 += order[0] == labels[i]
            top3 += labels[i] in order
            per_class[labels[i]][0] += order[0] == labels[i]
            per_class[labels[i]][1] += 1
            if order[0] != labels[i]:
                confusions.append((labels[i], order[0]))
    n = len(labels)
    return {"n": n, "top1": top1 / n, "top3": top3 / n,
            "per_class": {c: v[0] / v[1] for c, v in sorted(per_class.items())}, "confusions": confusions}
