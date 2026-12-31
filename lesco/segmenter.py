"""BiLSTM temporal segmenter: finds where each sign starts and ends inside a sentence.

Instead of classifying a moving window, the BiLSTM labels *every* V-JEPA time step
(one step = one tubelet = 2 frames) with either a sign class or ``<blank>`` (rest /
transition). Contiguous runs of the same label become sign segments with start/end
times.

Training data: we have no frame-level annotations of the sentence videos, so we
synthesise sentences by concatenating dense feature sequences of the isolated sign
videos (cropped to their active, moving part) separated by rest/transition steps,
with time-stretching and noise as augmentation.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

BLANK = "<blank>"


class BiLSTMSegmenter(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden: int = 192,
                 layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.inp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(dropout),
                                 nn.Linear(in_dim, hidden * 2), nn.GELU())
        self.lstm = nn.LSTM(hidden * 2, hidden, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * 2, num_classes))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.lstm(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return self.head(out)  # [B, T, K+1]


# --------------------------------------------------------------------------- data
@dataclass
class SignSequence:
    label: str
    feats: np.ndarray     # [S, D]
    active: np.ndarray    # [S] bool


def _stretch(x: np.ndarray, factor: float) -> np.ndarray:
    """Linear time-resampling of a [S, D] sequence."""
    s = len(x)
    n = max(1, int(round(s * factor)))
    if n == s or s == 1:
        return x if n == s else np.repeat(x, n, axis=0)
    pos = np.linspace(0, s - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, s - 1)
    w = (pos - lo)[:, None]
    return x[lo] * (1 - w) + x[hi] * w


class SyntheticSentences:
    """Generates (features, per-step labels) pairs that look like signed sentences."""

    def __init__(self, signs: list[SignSequence], class_to_id: dict[str, int],
                 min_signs: int = 2, max_signs: int = 5, seed: int = 0, jitter=None):
        self.signs = signs
        self.jitter = jitter          # optional per-sign location shift (hands.LocationJitter)
        self.class_to_id = class_to_id
        self.min_signs, self.max_signs = min_signs, max_signs
        self.rng = random.Random(seed)
        self.nprng = np.random.default_rng(seed)
        self.by_label: dict[str, list[SignSequence]] = {}
        for s in signs:
            self.by_label.setdefault(s.label, []).append(s)
        self.labels = sorted(self.by_label)
        # pool of rest steps (inactive head/tail of every sign video)
        rest = [s.feats[~s.active] for s in signs if (~s.active).any()]
        self.rest = np.concatenate(rest) if rest else np.concatenate([s.feats[:2] for s in signs])

    def _rest(self, n: int) -> np.ndarray:
        if n <= 0:
            return np.zeros((0, self.rest.shape[1]), dtype=np.float32)
        start = self.nprng.integers(0, max(1, len(self.rest) - n))
        chunk = self.rest[start:start + n]
        if len(chunk) < n:
            chunk = self.rest[self.nprng.integers(0, len(self.rest), n)]
        return chunk

    def sample(self) -> tuple[np.ndarray, np.ndarray]:
        k = self.rng.randint(self.min_signs, self.max_signs)
        chosen = self.rng.sample(self.labels, k) if k <= len(self.labels) else \
            [self.rng.choice(self.labels) for _ in range(k)]
        blank = self.class_to_id[BLANK]
        xs, ys = [self._rest(self.rng.randint(2, 8))], [np.full(0, blank)]
        ys[0] = np.full(len(xs[0]), blank)
        prev_last = None
        for i, lab in enumerate(chosen):
            seq = self.rng.choice(self.by_label[lab])
            idx = np.where(seq.active)[0]
            s, e = (idx[0], idx[-1] + 1) if len(idx) else (0, len(seq.feats))
            feats = self.jitter(seq.feats, self.nprng) if self.jitter is not None else seq.feats
            # in running signing the hands do not fully return to rest: keep a random
            # amount of the original lead-in / lead-out as "blank" context
            lead_in = self.rng.randint(0, min(2, s))
            lead_out = self.rng.randint(0, min(2, len(seq.feats) - e))
            core = _stretch(feats[s:e], self.rng.uniform(0.75, 1.3))
            pre = feats[s - lead_in:s]
            post = feats[e:e + lead_out]
            if prev_last is not None and self.rng.random() < 0.7:
                # co-articulation: hands travel from the previous sign to this one
                n = self.rng.randint(1, 4)
                w = np.linspace(0, 1, n + 2)[1:-1, None]
                trans = (1 - w) * prev_last[None] + w * core[0][None]
                xs.append(trans)
                ys.append(np.full(n, blank))
            xs += [pre, core, post]
            prev_last = (post[-1] if len(post) else core[-1])
            ys += [np.full(len(pre), blank), np.full(len(core), self.class_to_id[lab]),
                   np.full(len(post), blank)]
            if i < k - 1 and self.rng.random() < 0.5:
                gap = self._rest(self.rng.randint(1, 3))
                xs.append(gap)
                ys.append(np.full(len(gap), blank))
        tail = self._rest(self.rng.randint(2, 8))
        xs.append(tail)
        ys.append(np.full(len(tail), blank))
        x = np.concatenate(xs).astype(np.float32)
        y = np.concatenate(ys).astype(np.int64)
        x = x + self.nprng.normal(0, 0.05, x.shape).astype(np.float32) * x.std(0, keepdims=True)
        return x, y

    def batch(self, n: int):
        items = [self.sample() for _ in range(n)]
        lengths = torch.tensor([len(x) for x, _ in items])
        T, D = int(lengths.max()), items[0][0].shape[1]
        X = torch.zeros(n, T, D)
        Y = torch.full((n, T), -100, dtype=torch.long)
        for i, (x, y) in enumerate(items):
            X[i, :len(x)] = torch.from_numpy(x)
            Y[i, :len(y)] = torch.from_numpy(y)
        return X, Y, lengths


# ------------------------------------------------------------------------ training
def train_segmenter(train_signs: list[SignSequence], val_signs: list[SignSequence],
                    classes: list[str], cfg, log=print, loc_aug: dict | None = None) -> dict:
    torch.manual_seed(cfg.seed)
    all_classes = [BLANK] + sorted(classes)
    class_to_id = {c: i for i, c in enumerate(all_classes)}

    stacked = np.concatenate([s.feats for s in train_signs])
    mean, std = stacked.mean(0), stacked.std(0) + 1e-6

    def norm(signs):
        return [SignSequence(s.label, (s.feats - mean) / std, s.active) for s in signs]

    jitter = None
    if loc_aug is not None:
        from .hands import LocationJitter
        jitter = LocationJitter(loc_aug, mean, std)
    gen_train = SyntheticSentences(norm(train_signs), class_to_id, cfg.min_signs, cfg.max_signs, cfg.seed,
                                   jitter=jitter)
    gen_val = SyntheticSentences(norm(val_signs), class_to_id, cfg.min_signs, cfg.max_signs, cfg.seed + 1) \
        if val_signs else None
    val_batches = [gen_val.batch(cfg.train_batch_size) for _ in range(4)] if gen_val else []

    device = "cpu"  # LSTMs are small; CPU avoids MPS packed-sequence limitations
    model = BiLSTMSegmenter(stacked.shape[1], len(all_classes), cfg.hidden_size,
                            cfg.num_layers, cfg.dropout).to(device)
    weights = torch.ones(len(all_classes))
    weights[class_to_id[BLANK]] = cfg.blank_weight
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
    steps_per_epoch = math.ceil(cfg.samples_per_epoch / cfg.train_batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.epochs * steps_per_epoch)

    best = {"val_acc": -1.0}
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total = 0.0
        for _ in range(steps_per_epoch):
            X, Y, L = gen_train.batch(cfg.train_batch_size)
            logits = model(X.to(device), L)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), Y.reshape(-1).to(device),
                                   weight=weights.to(device), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        msg = f"epoch {epoch:3d}/{cfg.epochs}  loss {total / steps_per_epoch:.4f}"
        if val_batches:
            m = _evaluate_frames(model, val_batches, class_to_id[BLANK])
            msg += f"  val frame-acc {m['acc']:.3f}  val sign-acc {m['sign_acc']:.3f}"
            if m["acc"] > best["val_acc"]:
                best = {"val_acc": m["acc"], "epoch": epoch,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        log(msg)

    state = best.get("state") or model.state_dict()
    return {
        "state_dict": state,
        "classes": all_classes,
        "in_dim": int(stacked.shape[1]),
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "hparams": {"hidden": cfg.hidden_size, "layers": cfg.num_layers, "dropout": cfg.dropout},
        "best_epoch": best.get("epoch", cfg.epochs),
        "val_acc": best["val_acc"],
    }


@torch.no_grad()
def _evaluate_frames(model, batches, blank_id: int) -> dict:
    model.eval()
    correct = total = sc = st = 0
    for X, Y, L in batches:
        pred = model(X, L).argmax(-1)
        valid = Y != -100
        correct += (pred[valid] == Y[valid]).sum().item()
        total += valid.sum().item()
        signs = valid & (Y != blank_id)
        sc += (pred[signs] == Y[signs]).sum().item()
        st += signs.sum().item()
    return {"acc": correct / max(total, 1), "sign_acc": sc / max(st, 1)}


def load_segmenter(path):
    """Returns ([(model, ckpt), ...], meta). A file holds one model or an ensemble."""
    raw = torch.load(path, map_location="cpu", weights_only=False)
    members = raw["members"] if "members" in raw else [raw]
    models = []
    for ck in members:
        hp = ck["hparams"]
        m = BiLSTMSegmenter(ck["in_dim"], len(ck["classes"]), hp["hidden"], hp["layers"], hp["dropout"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models.append((m, ck))
    meta = {"classes": members[0]["classes"], "n_members": len(members),
            "signature": raw.get("signature", members[0].get("signature")),
            "folds": raw.get("folds"), "hands": raw.get("hands", members[0].get("hands"))}
    return models, meta


# ------------------------------------------------------------------------ decoding
@dataclass
class Segment:
    label: str
    start: float
    end: float
    lstm_conf: float
    proto_label: str | None = None
    proto_score: float | None = None
    final_label: str | None = None
    final_conf: float | None = None
    candidates: list | None = None   # [(label, probability), ...] best first
    status: str = "confirmed"        # confirmed | uncertain (low LSTM conf or too short)
    dtw_label: str | None = None
    dtw_score: float | None = None
    note: str | None = None


@torch.no_grad()
def frame_probabilities(models, meta, feats: np.ndarray) -> np.ndarray:
    """Per-step class probabilities [T, K+1], averaged over the ensemble members."""
    out = []
    for model, ck in models:
        x = (feats - ck["mean"]) / ck["std"]
        X = torch.from_numpy(x.astype(np.float32))[None]
        out.append(model(X, torch.tensor([len(x)]))[0].softmax(-1).numpy())
    return np.mean(out, axis=0)


def decode_segments(probs: np.ndarray, times: np.ndarray, classes: list[str],
                    smooth: int = 3, min_steps: int = 3, min_conf: float = 0.4,
                    merge_gap: float = 0.7, blank_scale: float = 1.0) -> list[Segment]:
    """Smooth per-step probabilities, take argmax runs, drop short/low-confidence runs.

    ``blank_scale`` < 1 penalises the blank class before the argmax, so more steps become sign
    runs (higher recall); 1.0 leaves the decoding unchanged."""
    if smooth > 1:
        k = np.ones(smooth) / smooth
        probs = np.stack([np.convolve(probs[:, c], k, mode="same") for c in range(probs.shape[1])], 1)
    blank = classes.index(BLANK)
    if blank_scale != 1.0:
        probs = probs.copy()
        probs[:, blank] *= blank_scale
    pred = probs.argmax(1)
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.1
    segments: list[Segment] = []
    i = 0
    while i < len(pred):
        j = i
        while j + 1 < len(pred) and pred[j + 1] == pred[i]:
            j += 1
        c = pred[i]
        if c != blank and (j - i + 1) >= min_steps:
            conf = float(probs[i:j + 1, c].mean())
            if conf >= min_conf:
                segments.append(Segment(classes[c], float(times[i]), float(times[j]) + step, conf))
        i = j + 1
    # merge consecutive segments with the same label separated by a tiny gap
    merged: list[Segment] = []
    for s in segments:
        if merged and merged[-1].label == s.label and s.start - merged[-1].end <= max(merge_gap, 2 * step):
            merged[-1].end = s.end
            merged[-1].lstm_conf = max(merged[-1].lstm_conf, s.lstm_conf)
        else:
            merged.append(s)
    return merged
