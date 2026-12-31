"""95 % bootstrap confidence intervals (percentile, B = 10 000) for the reported metrics.

Sentences: the 20 sentences are resampled with replacement and the corpus metrics
(SER, sign accuracy, precision, recall, F1, exact-sentence rate) are recomputed from
artifacts/evaluation.json (confirmed signs of the current system).

Isolated signs: the 117 dictionary videos are resampled with replacement and top-1,
top-3 and macro-F1 are recomputed from the per-video predictions of
experiments/isolated_cv.py (artifacts/isolated_cv/predictions.npz, averaged over its
repetitions). Differences between two classifiers are *paired*: both are scored on the
same resampled videos, and p is the share of resamples where the difference is <= 0
(one-sided).

Output: artifacts/bootstrap_ci.json and .log. Usage: .venv/bin/python experiments/bootstrap_ci.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesco.config import Config  # noqa: E402
from lesco.evaluation import compare, summarize  # noqa: E402

B = 10_000
rng = np.random.RandomState(0)
cfg = Config()
out = {"B": B}
lines = []


def log(s=""):
    print(s, flush=True)
    lines.append(s)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


# ------------------------------------------------------------------ sentences
ev = json.loads((cfg.artifacts_dir / "evaluation.json").read_text())
rows = []
for s in ev["per_sentence"]:
    r = compare(s["reference"], s["confirmed"])
    r.update(ref=s["reference"], hyp=s["confirmed"])
    rows.append(r)
keys = ["SER", "sign_acc", "precision", "recall", "f1", "sentence_acc"]
point = summarize(rows)
boot = {k: [] for k in keys}
for _ in range(B):
    m = summarize([rows[i] for i in rng.randint(0, len(rows), len(rows))])
    for k in keys:
        boot[k].append(m[k])
out["sentences"] = {k: {"value": point[k], "ci95": ci(boot[k])} for k in keys}
log(f"Sentences (n = {len(rows)}, confirmed signs), 95 % CI over sentences")
for k in keys:
    lo, hi = out["sentences"][k]["ci95"]
    log(f"  {k:13s} {point[k]:.3f}  [{lo:.3f}, {hi:.3f}]")

# ------------------------------------------------------------------ isolated signs
pz = np.load(cfg.artifacts_dir / "isolated_cv" / "predictions.npz")
y, K = pz["y"], len(pz["classes"])
N = len(y)
models = sorted({k.split("|")[0] for k in pz.files if "|" in k})
P = {m: pz[f"{m}|pred"] for m in models}            # [R, N]
H3 = {m: pz[f"{m}|top3"] for m in models}


def scores(m, idx):
    pred = P[m][:, idx]                              # [R, n]
    acc = (pred == y[idx]).mean()
    top3 = H3[m][:, idx].mean()
    cm = np.zeros((K, K))
    np.add.at(cm, (np.broadcast_to(y[idx], pred.shape).ravel(), pred.ravel()), 1)
    tp, sup, prd = np.diag(cm), cm.sum(1), cm.sum(0)
    pr = np.divide(tp, prd, out=np.zeros(K), where=prd > 0)
    rc = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
    f1 = np.divide(2 * pr * rc, pr + rc, out=np.zeros(K), where=pr + rc > 0)
    present = sup > 0
    return acc, top3, f1[present].mean()


idxs = [rng.randint(0, N, N) for _ in range(B)]
full = np.arange(N)
iso_boot = {m: np.array([scores(m, ix) for ix in idxs]) for m in models}
out["isolated"] = {}
log("")
log(f"Isolated signs (n = {N} videos, stratified 3-fold CV), 95 % CI over videos")
log(f"  {'classifier / features':32s} {'top-1':>22s} {'top-3':>22s} {'macro-F1':>22s}")
for m in models:
    pt = scores(m, full)
    c = [ci(iso_boot[m][:, j]) for j in range(3)]
    out["isolated"][m] = {n: {"value": float(v), "ci95": cc} for n, v, cc in zip(("top1", "top3", "macro_f1"), pt, c)}
    log(f"  {m:32s} " + " ".join(f"{v:.3f} [{cc[0]:.3f}, {cc[1]:.3f}]" for v, cc in zip(pt, c)))

PAIRS = [
    ("temporal / V-JEPA", "prototype / V-JEPA"),                  # time modelling, same features
    ("temporal / V-JEPA+hands", "prototype / V-JEPA+hands"),
    ("temporal / V-JEPA+hands", "temporal / hands"),              # does V-JEPA add to the hands?
    ("temporal / V-JEPA+hands", "temporal / V-JEPA"),             # do the hands add to V-JEPA?
    ("temporal / hands", "temporal / V-JEPA"),
    ("temporal / V-JEPA", "temporal / videomae"),                 # encoder comparison
    ("temporal / V-JEPA", "temporal / dinov2"),
    ("temporal / V-JEPA+hands", "temporal / videomae+hands"),
    ("temporal / V-JEPA+hands", "temporal / dinov2+hands"),
    ("temporal / V-JEPA", "temporal / dinov2_378"),               # resolution-matched DINOv2
    ("temporal / V-JEPA+hands", "temporal / dinov2_378+hands"),
    ("temporal / dinov2_378", "temporal / dinov2"),
    ("prototype / V-JEPA", "prototype / videomae"),
    ("prototype / V-JEPA", "prototype / dinov2"),
]
out["paired"] = []
log("")
log("Paired differences (A - B) on the same resampled videos; p = P(diff <= 0)")
for a, b in PAIRS:
    if a not in P or b not in P:
        continue
    pa, pb = scores(a, full), scores(b, full)
    d = iso_boot[a] - iso_boot[b]
    rec = {"A": a, "B": b}
    parts = []
    for j, n in enumerate(("top1", "top3", "macro_f1")):
        rec[n] = {"diff": float(pa[j] - pb[j]), "ci95": ci(d[:, j]), "p": float((d[:, j] <= 0).mean())}
        parts.append(f"{n} {pa[j] - pb[j]:+.3f} [{ci(d[:, j])[0]:+.3f}, {ci(d[:, j])[1]:+.3f}] p={rec[n]['p']:.3f}")
    out["paired"].append(rec)
    log(f"  {a} - {b}")
    log("     " + "   ".join(parts))

(cfg.artifacts_dir / "bootstrap_ci.json").write_text(json.dumps(out, indent=1))
(cfg.artifacts_dir / "bootstrap_ci.log").write_text("\n".join(lines) + "\n")
