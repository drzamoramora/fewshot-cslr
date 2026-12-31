"""Isolated-sign classification on LESCO-Signs with repeated stratified 3-fold CV.

Each class has 3 dictionary videos (violento has 6: violento + agredir). In every fold one
video per class is held out for test and the classifier is trained on the other two, so
e.g. ataquecorazon_1 + ataquecorazon_2 must predict ataquecorazon_3. The assignment of
videos to folds is shuffled independently per class in each repetition, so over the
repetitions every video is tested against different training partners (the
"permutations"). Every video is tested exactly once per repetition.

Classifiers (all see only the training fold):
  * prototype  - cosine nearest class mean of the active-part mean vector
  * temporal   - TemporalSignNet (conv + BiGRU + attention) on the step sequence
Feature sets: V-JEPA only, MediaPipe hands only, V-JEPA + hands.

Note: signer normalisation and hand-feature standardisation are fitted on all dictionary
videos without labels (unsupervised); classifier statistics are fitted on train only.

Outputs (artifacts/isolated_cv/): results.json, run.log, per_class_<model>.csv,
confusion_<model>.csv and confusion_<model>.png (counts summed over repetitions).

Usage: .venv/bin/python experiments/isolated_cv.py [--repeats 5] [--quick]
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesco.classifier import PrototypeClassifier  # noqa: E402
from lesco.config import Config  # noqa: E402
from lesco.pipeline import FeatureSet, active_mean, bank_and_norm  # noqa: E402
from lesco.temporal import TemporalClassifier, _active_span, train_temporal  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--repeats", type=int, default=5)
ap.add_argument("--quick", action="store_true", help="prototype only (seconds instead of minutes)")
ap.add_argument("--extra", nargs="*", default=[],
                help="other frozen encoders from experiments/encoder_baselines.py (videomae, dinov2)")
ap.add_argument("--only", nargs="*", default=None, help="run only these feature sets")
ap.add_argument("--face", action="store_true", help="add feature sets with the body-zone block (hands+face)")
ap.add_argument("--two", action="store_true", help="add feature sets with the two-hand block")
ap.add_argument("--closure", action="store_true", help="add feature sets with the hand-closure block")
ap.add_argument("--expr", action="store_true",
                help="add feature sets with the facial-expression block (MediaPipe face blendshapes)")
ap.add_argument("--out", default="isolated_cv", help="output folder under artifacts/")
args = ap.parse_args()

cfg = Config()
out_dir = cfg.artifacts_dir / args.out
out_dir.mkdir(parents=True, exist_ok=True)
log_f = open(out_dir / "run.log", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_f.write(s + "\n")
    log_f.flush()


bank, norm = bank_and_norm(cfg)
labels = list(bank["labels"])
act = bank["seq_active"]
classes = sorted(set(labels))
K, N = len(classes), len(labels)
y = np.array([classes.index(l) for l in labels])
paths = [str(p) for p in bank.get("paths", [""] * N)]

fs = FeatureSet(replace(cfg, use_hands=True), bank, norm)
FEATS = {
    "V-JEPA": fs.jepa,
    "hands": fs.hands.bank_steps,
    "V-JEPA+hands": fs.bank_seqs,
}


def signer_norm(seqs: list[np.ndarray]) -> list[np.ndarray]:
    """Same label-free signer normalisation as V-JEPA, with V-JEPA's signer clusters."""
    seqs = [np.asarray(f, np.float32) for f in seqs]
    mu = [np.concatenate([f for f, c in zip(seqs, norm.assign) if c == k]).mean(0) for k in range(cfg.n_signers)]
    return [f - mu[c] for f, c in zip(seqs, norm.assign)]


def med_norm(seqs):
    return float(np.median(np.linalg.norm(np.concatenate(seqs), axis=1)))


for enc_name in args.extra:
    import torch
    eb = torch.load(cfg.artifacts_dir / "baselines" / f"bank_{enc_name}.pt", weights_only=False)
    assert list(eb["paths"]) == list(bank["paths"]), "baseline bank is not aligned with sign_bank.pt"
    seqs = signer_norm(eb["seq_feats"])
    gain = med_norm(seqs) / med_norm(fs.jepa)          # hand block at the same relative weight
    FEATS[enc_name] = seqs
    FEATS[f"{enc_name}+hands"] = [np.concatenate([f, h * gain], 1) for f, h in zip(seqs, fs.hands.bank_steps)]
if args.face:
    fz = FeatureSet(replace(cfg, use_hands=True, face_zones=True), bank, norm)
    FEATS["hands+face"] = fz.hands.bank_steps
    FEATS["V-JEPA+hands+face"] = fz.bank_seqs
if args.two:
    for face in (False, True):
        ft = FeatureSet(replace(cfg, use_hands=True, face_zones=face, two_hand=True), bank, norm)
        tag = "+face" if face else ""
        FEATS[f"hands{tag}+2h"] = ft.hands.bank_steps
        FEATS[f"V-JEPA+hands{tag}+2h"] = ft.bank_seqs
if args.closure:
    for face, two in ((False, False), (False, True), (True, True)):
        fc = FeatureSet(replace(cfg, use_hands=True, face_zones=face, two_hand=two, closure=True), bank, norm)
        tag = ("+face" if face else "") + ("+2h" if two else "") + "+close"
        FEATS[f"hands{tag}"] = fc.hands.bank_steps
        FEATS[f"V-JEPA+hands{tag}"] = fc.bank_seqs
if args.expr:
    for face, two in ((False, False), (True, True)):
        fe = FeatureSet(replace(cfg, use_hands=True, face_zones=face, two_hand=two, face_expr=True), bank, norm)
        tag = ("+face" if face else "") + ("+2h" if two else "") + "+expr"
        FEATS[f"hands{tag}"] = fe.hands.bank_steps
        FEATS[f"V-JEPA+hands{tag}"] = fe.bank_seqs
if args.only:
    FEATS = {k: v for k, v in FEATS.items() if k in args.only}
MODELS = [(f, "prototype") for f in FEATS] + ([] if args.quick else [(f, "temporal") for f in FEATS])


def make_folds(rng: np.random.RandomState) -> np.ndarray:
    """Stratified: per class, a random order of its videos, video at position p -> fold p % 3."""
    fold = np.empty(N, int)
    for c in range(K):
        idx = np.flatnonzero(y == c)
        fold[rng.permutation(idx)] = np.arange(len(idx)) % 3
    return fold


def predict_fold(feat: str, model: str, tr: np.ndarray, te: np.ndarray, seed: int) -> np.ndarray:
    """Class-probability-like scores [len(te), K] in the global class order."""
    seqs = FEATS[feat]
    if model == "prototype":
        X = active_mean(seqs, act)
        clf = PrototypeClassifier(center=False).fit(X[tr], [labels[i] for i in tr])
        s = clf.scores(X[te])
        order = [clf.labels_.index(c) for c in classes]
        return s[:, order]
    ck = train_temporal([seqs[i] for i in tr], [act[i] for i in tr], [labels[i] for i in tr], cfg, seed=seed)
    clf = TemporalClassifier(ck)
    order = [clf.classes.index(c) for c in classes]
    out = []
    for i in te:
        s, e = _active_span(act[i])
        out.append(clf.probabilities(seqs[i][s:e])[order])
    return np.stack(out)


def metrics(cm: np.ndarray) -> dict:
    tp = np.diag(cm).astype(float)
    sup, pred = cm.sum(1), cm.sum(0)
    prec = np.divide(tp, pred, out=np.zeros(K), where=pred > 0)
    rec = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    return {"accuracy": float(tp.sum() / cm.sum()), "macro_precision": float(prec.mean()),
            "macro_recall": float(rec.mean()), "macro_f1": float(f1.mean()),
            "per_class": {c: {"precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
                              "support": int(sup[k])} for k, c in enumerate(classes)}}


log(f"{N} videos, {K} classes, chance top-1 {1 / K:.3f}; stratified 3-fold x {args.repeats} repetitions")
results = {}
preds = {}                     # per-video predictions, for the bootstrap confidence intervals
for feat, model in MODELS:
    name = f"{model} / {feat}"
    t0 = time.time()
    cm_total = np.zeros((K, K), int)
    reps = []
    P = np.zeros((args.repeats, N), int)
    H3 = np.zeros((args.repeats, N), bool)
    for r in range(args.repeats):
        fold = make_folds(np.random.RandomState(100 + r))
        cm = np.zeros((K, K), int)
        top3 = 0
        for k in range(3):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            S = predict_fold(feat, model, tr, te, seed=cfg.seed + 10 * r + k)
            for i, s in zip(te, S):
                rank = np.argsort(-s)
                cm[y[i], rank[0]] += 1
                top3 += y[i] in rank[:3]
                P[r, i], H3[r, i] = rank[0], y[i] in rank[:3]
        m = metrics(cm)
        reps.append({"accuracy": m["accuracy"], "top3": top3 / N, "macro_f1": m["macro_f1"]})
        cm_total += cm
    preds[name] = {"pred": P, "top3": H3}
    agg = {k: (float(np.mean([r[k] for r in reps])), float(np.std([r[k] for r in reps])))
           for k in ("accuracy", "top3", "macro_f1")}
    pooled = metrics(cm_total)
    confusions = sorted(((int(cm_total[a, b]), classes[a], classes[b]) for a in range(K) for b in range(K)
                         if a != b and cm_total[a, b] > 0), reverse=True)
    results[name] = {"repetitions": reps, "mean_std": agg, "pooled": {k: v for k, v in pooled.items()},
                     "top_confusions": [{"true": t, "pred": p, "count": c} for c, t, p in confusions[:15]]}
    log(f"{name:28s} acc {agg['accuracy'][0]:.3f}±{agg['accuracy'][1]:.3f}   "
        f"top-3 {agg['top3'][0]:.3f}±{agg['top3'][1]:.3f}   macro-F1 {agg['macro_f1'][0]:.3f}±{agg['macro_f1'][1]:.3f}"
        f"   ({time.time() - t0:.0f}s)")
    log("   most frequent confusions (true -> predicted, count over all repetitions): "
        + ", ".join(f"{t}->{p} {c}" for c, t, p in confusions[:8]))

    slug = f"{model}_{feat}".replace("+", "_").replace("-", "").lower()
    np.savetxt(out_dir / f"confusion_{slug}.csv", cm_total, fmt="%d", delimiter=",",
               header="rows=true, cols=predicted: " + ",".join(classes))
    with open(out_dir / f"per_class_{slug}.csv", "w") as f:
        f.write("class,precision,recall,f1,support\n")
        for c, v in pooled["per_class"].items():
            f.write(f"{c},{v['precision']:.3f},{v['recall']:.3f},{v['f1']:.3f},{v['support']}\n")

    # confusion matrix figure: row-normalised (recall), one-hue sequential ramp
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5",
                                                      "#1c5cab", "#0d366b"])
    R = cm_total / np.maximum(cm_total.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(12, 11))
    im = ax.imshow(R, cmap=cmap, vmin=0, vmax=1)
    ax.set_xticks(range(K), classes, rotation=90, fontsize=8, color="#333333")
    ax.set_yticks(range(K), classes, fontsize=8, color="#333333")
    ax.set_xlabel("Predicted sign", color="#333333")
    ax.set_ylabel("True sign", color="#333333")
    ax.set_title(f"LESCO-Signs, {name}: stratified 3-fold CV x {args.repeats}\n"
                 f"accuracy {agg['accuracy'][0]:.3f}, macro-F1 {agg['macro_f1'][0]:.3f} "
                 f"(row-normalised; cell = share of the class's test predictions)", fontsize=10, color="#111111")
    for a in range(K):
        for b in range(K):
            if R[a, b] >= 0.2:
                ax.text(b, a, f"{R[a, b]:.1f}"[1:] if R[a, b] < 1 else "1", ha="center", va="center",
                        fontsize=6, color="white" if R[a, b] > 0.5 else "#111111")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(K + 1) - .5, minor=True)
    ax.set_yticks(np.arange(K + 1) - .5, minor=True)
    ax.grid(which="minor", color="#eeeeee", linewidth=0.5)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, fraction=0.035, pad=0.02)
    cb.outline.set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / f"confusion_{slug}.png", dpi=150)
    plt.close(fig)

(out_dir / "results.json").write_text(json.dumps(
    {"n_videos": N, "n_classes": K, "classes": classes, "repeats": args.repeats, "folds": 3,
     "fold_seeds": [100 + r for r in range(args.repeats)], "results": results}, indent=1))
np.savez(out_dir / "predictions.npz", y=y, classes=np.array(classes),
         **{f"{k}|pred": v["pred"] for k, v in preds.items()}, **{f"{k}|top3": v["top3"] for k, v in preds.items()})
log(f"saved to {out_dir}")
