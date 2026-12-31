"""End-to-end recogniser: V-JEPA features -> BiLSTM segments -> 3-way verified glosses.

For every segment proposed by the BiLSTM (ensemble), three independent sources score
the 39 classes and are fused:

* LSTM      - mean per-step probabilities over the segment;
* prototype - cosine of the segment's mean feature to each class prototype;
* DTW       - subsequence-DTW cost of every dictionary example inside the segment
              (+/- a small margin), i.e. the *trajectory* of the sign, not just its mean.

A duration prior then demotes segments that are much shorter than the class's typical
duration in the dictionary (e.g. 0.4 s "hijo" blips in transitions) to *uncertain*.
"""
from __future__ import annotations

import numpy as np

from .classifier import PrototypeClassifier
from .config import Config
from .probe import prep, subsequence_dtw
from .segmenter import decode_segments, frame_probabilities, load_segmenter


# ------------------------------------------------------------------------ helpers
def bank_and_norm(cfg: Config):
    from .features import load_sign_bank
    from .normalize import SignerNormalizer
    bank = load_sign_bank(cfg)
    return bank, SignerNormalizer(bank, cfg.n_signers, cfg.seed)


def active_mean(seqs: list[np.ndarray], actives: list[np.ndarray]) -> np.ndarray:
    return np.stack([f[a].mean(0) if a.any() else f.mean(0) for f, a in zip(seqs, actives)])


def active_part(f: np.ndarray, a: np.ndarray, min_steps: int = 3) -> np.ndarray:
    return f[a] if a.sum() >= min_steps else f


def sentence_feats(cfg: Config, entry: dict, norm) -> np.ndarray:
    return norm.seq(entry["feats"], entry["appearance"], cfg.sentence_norm)


def hand_signature(cfg: Config) -> dict | None:
    if not cfg.use_hands:
        return None
    from .hands import CLOSE_VERSION, FACE_VERSION, FEATURE_VERSION, HAND_VERSION, TWO_VERSION
    sig = {"weight": cfg.hand_weight, "version": HAND_VERSION, "features": FEATURE_VERSION}
    if cfg.face_zones:                      # key only present when on: older checkpoints still match
        sig["face"] = FACE_VERSION
    if cfg.two_hand:
        sig["two_hand"] = TWO_VERSION
    if getattr(cfg, "closure", False):
        sig["closure"] = CLOSE_VERSION
    if not getattr(cfg, "use_visual", True):
        sig["visual"] = False
    if getattr(cfg, "face_expr", False):
        from .face import EXPR_VERSION
        sig["face_expr"] = EXPR_VERSION
    return sig


class FeatureSet:
    """Dictionary and sentence sequences fed to the recogniser: signer-normalised V-JEPA
    steps, optionally followed by the MediaPipe hand block (``cfg.use_hands``)."""

    def __init__(self, cfg: Config, bank: dict, norm):
        self.cfg, self.norm = cfg, norm
        self.jepa = norm.bank_seqs(bank)
        self.hands = None
        if cfg.use_hands:
            from .hands import HandFeaturizer
            self.hands = HandFeaturizer(cfg, bank, self.jepa)
            if not getattr(cfg, "use_visual", True):          # landmarks only
                self.bank_seqs = list(self.hands.bank_steps)
            else:
                self.bank_seqs = [np.concatenate([j, h], 1) for j, h in zip(self.jepa, self.hands.bank_steps)]
        elif not getattr(cfg, "use_visual", True):
            raise ValueError("--no-visual needs the hand channel")
        else:
            self.bank_seqs = self.jepa

    def sentence(self, entry: dict) -> np.ndarray:
        f = sentence_feats(self.cfg, entry, self.norm)
        if self.hands is None:
            return f
        h = self.hands.for_video(entry["path"], len(f))
        return h if not getattr(self.cfg, "use_visual", True) else np.concatenate([f, h], 1)


def gloss_text(segs) -> str:
    """MI ESPOSO (hijo?) AGREDIR - uncertain signs in lower case with '?'."""
    return " ".join(s.final_label.upper() if s.status == "confirmed" else f"({s.final_label}?)"
                    for s in segs) or "(none)"


def dedup(seq: list[str]) -> list[str]:
    return [g for i, g in enumerate(seq) if i == 0 or g != seq[i - 1]]


def softmax_neg(costs: np.ndarray, tau: float) -> np.ndarray:
    z = -costs / tau
    z -= z.max()
    p = np.exp(z)
    return p / p.sum()


# --------------------------------------------------------------------- DTW scorer
class DTWScorer:
    """Class probabilities from subsequence-DTW against every dictionary example."""

    def __init__(self, bank_seqs, actives, labels, classes):
        self.queries = [prep(active_part(f, a)) for f, a in zip(bank_seqs, actives)]
        self.labels = labels
        self.classes = classes
        self.idx = {c: i for i, c in enumerate(classes)}
        self.tau, self.loo_acc = self._calibrate()

    def class_costs(self, x: np.ndarray, exclude: int | None = None) -> np.ndarray:
        """Min cost per class of aligning each dictionary example inside x (normalised)."""
        x = prep(x)
        costs = np.full(len(self.classes), np.inf, dtype=np.float32)
        for i, (q, lab) in enumerate(zip(self.queries, self.labels)):
            if i == exclude:
                continue
            if len(x) < 2:
                c = float((1 - q @ x.T).min(1).mean())
            else:
                c = subsequence_dtw(q, x)[0]
            j = self.idx[lab]
            costs[j] = min(costs[j], c)
        return costs

    def _calibrate(self):
        """Temperature by leave-one-out on the dictionary itself (no sentence data)."""
        all_costs, y = [], []
        for i, q in enumerate(self.queries):
            all_costs.append(self.class_costs(q, exclude=i))
            y.append(self.idx[self.labels[i]])
        C, y = np.stack(all_costs), np.array(y)
        acc = float((C.argmin(1) == y).mean())
        best_tau, best_nll = 0.05, np.inf
        for tau in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2]:
            nll = -np.mean([np.log(softmax_neg(c, tau)[t] + 1e-9) for c, t in zip(C, y)])
            if nll < best_nll:
                best_tau, best_nll = tau, nll
        return best_tau, acc

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        return softmax_neg(self.class_costs(x), self.tau)


# ---------------------------------------------------------------------- recogniser
class Recognizer:
    def __init__(self, cfg: Config, segmenter_path=None):
        self.cfg = cfg
        self.bank, self.norm = bank_and_norm(cfg)
        self.models, self.meta = load_segmenter(segmenter_path or cfg.segmenter_path)
        if self.meta.get("signature") != cfg.encoder_signature():
            raise RuntimeError("segmenter was trained with different encoder settings; retrain it")
        if self.meta.get("hands") != hand_signature(cfg):
            raise RuntimeError(f"segmenter hand channel {self.meta.get('hands')} does not match the "
                               f"configuration {hand_signature(cfg)}; use/omit --hands or retrain")
        self.classes = self.meta["classes"]           # [<blank>, sorted labels...]
        self.labels = self.classes[1:]
        self.features = FeatureSet(cfg, self.bank, self.norm)
        self.bank_seqs = self.features.bank_seqs
        actives = self.bank["seq_active"]
        self.clf = PrototypeClassifier(center=False).fit(active_mean(self.bank_seqs, actives),
                                                         self.bank["labels"])
        assert self.clf.labels_ == self.labels
        self.temporal = None
        if cfg.verifier == "temporal":
            import torch
            from .temporal import TemporalClassifier
            if not cfg.temporal_path.exists():
                raise RuntimeError("temporal sign classifier not found; run `python -m lesco train` "
                                   "(or use --verifier prototype)")
            ck = torch.load(cfg.temporal_path, map_location="cpu", weights_only=False)
            if ck.get("signature") != cfg.encoder_signature() or ck.get("hands") != hand_signature(cfg):
                raise RuntimeError("temporal sign classifier was trained with other features; retrain it")
            self.temporal = TemporalClassifier(ck)
            assert self.temporal.classes == self.labels
        self.dtw = DTWScorer(self.bank_seqs, actives, self.bank["labels"], self.labels) \
            if cfg.use_dtw else None
        # typical active duration of each sign in the dictionary (seconds)
        step = 2.0 / cfg.target_fps
        durs: dict[str, list[float]] = {}
        for lab, a in zip(self.bank["labels"], actives):
            durs.setdefault(lab, []).append(max(int(a.sum()), 1) * step)
        self.durations = {k: float(np.median(v)) for k, v in durs.items()}

    def weights(self) -> tuple[float, float, float]:
        c = self.cfg
        w = np.array([c.w_lstm, c.w_proto, c.w_dtw if self.dtw else 0.0])
        w = w / w.sum()
        return tuple(float(v) for v in w)

    def transcribe(self, entry: dict, top_k: int = 3, verify: bool = True):
        return self.transcribe_features(self.features.sentence(entry), entry["times"], top_k, verify)

    def transcribe_features(self, feats: np.ndarray, times: np.ndarray, top_k: int = 3, verify: bool = True):
        """Same as ``transcribe`` for already built features (V-JEPA, signer-normalised, plus
        the scaled hand block), e.g. from a live camera."""
        cfg = self.cfg
        probs = frame_probabilities(self.models, self.meta, feats)
        segs = decode_segments(probs, times, self.classes, cfg.smooth_steps,
                               cfg.min_segment_steps, cfg.min_confidence, cfg.merge_gap,
                               cfg.blank_scale)
        w_l, w_p, w_d = self.weights()
        for s in segs:
            m = (times >= s.start) & (times < s.end)
            lstm_p = probs[m].mean(0)[1:]
            lstm_p = lstm_p / (lstm_p.sum() + 1e-8)
            scores = lstm_p
            if verify:
                if self.temporal is not None:      # the segment as a movement over time
                    mw = (times >= s.start - cfg.dtw_margin / 2) & (times < s.end + cfg.dtw_margin / 2)
                    pp = self.temporal.probabilities(feats[mw])
                else:                              # the segment as one mean vector
                    pp = self.clf.probabilities(feats[m].mean(0)[None])[0]
                s.proto_label, s.proto_score = self.labels[int(pp.argmax())], float(pp.max())
                scores = w_l * lstm_p + w_p * pp
                if self.dtw is not None:
                    pad = cfg.dtw_margin
                    mw = (times >= s.start - pad) & (times < s.end + pad)
                    pd = self.dtw.probabilities(feats[mw])
                    s.dtw_label, s.dtw_score = self.labels[int(pd.argmax())], float(pd.max())
                    scores = scores + w_d * pd
                scores = scores / scores.sum()
            order = np.argsort(-scores)[:top_k]
            s.candidates = [(self.labels[j], float(scores[j])) for j in order]
            s.final_label, s.final_conf = s.candidates[0]

        # fusion can relabel a segment to match its neighbour: merge those repeats again
        merged = []
        for s in segs:
            if merged and merged[-1].final_label == s.final_label and s.start - merged[-1].end <= cfg.merge_gap:
                prev = merged[-1]
                prev.end = s.end
                prev.final_conf = max(prev.final_conf, s.final_conf)
                prev.lstm_conf = max(prev.lstm_conf, s.lstm_conf)
                if s.dtw_label == prev.final_label:
                    prev.dtw_label, prev.dtw_score = s.dtw_label, s.dtw_score
            else:
                merged.append(s)

        for s in merged:
            s.status = "confirmed" if s.lstm_conf >= cfg.confirm_threshold else "uncertain"
            if cfg.dtw_must_agree and s.dtw_label is not None and s.dtw_label != s.final_label:
                # the trajectory match points to another sign: do not confirm
                s.status = "uncertain"
                s.note = f"DTW says {s.dtw_label}"
            if cfg.use_duration_prior:
                typical = self.durations.get(s.final_label, 0.0)
                if (s.end - s.start) < cfg.min_duration_frac * typical:
                    s.status = "uncertain"
                    s.note = f"short: {s.end - s.start:.2f}s < {cfg.min_duration_frac:.0%} of {typical:.2f}s"
            if (cfg.confirm_by_agreement and s.status == "uncertain" and s.proto_label is not None
                    and s.dtw_label is not None and s.proto_label == s.dtw_label == s.final_label):
                # both independent verifiers vote for the fused label: confirm it
                s.status = "confirmed"
                s.note = f"verifiers agree ({cfg.verifier} + DTW)" + (f"; was {s.note}" if s.note else "")

        if cfg.possessive_rule:
            from .config import NOUN_CLASSES, POSSESSIVES
            # a possessive modifies the next sign (CENAREC: "Pro1.Pos ... preceda a la seña
            # nominal"); the next segment counts whether confirmed or uncertain
            for i, s in enumerate(merged):
                if s.status != "confirmed" or s.final_label not in POSSESSIVES:
                    continue
                nxt = merged[i + 1].final_label if i + 1 < len(merged) else None
                if nxt not in NOUN_CLASSES:
                    s.status = "uncertain"
                    s.note = f"possessive without a following noun (next: {nxt or 'end'})"
        return merged, probs
