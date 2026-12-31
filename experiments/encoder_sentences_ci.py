"""Paired bootstrap over sentences for E11 (V-JEPA vs DINOv2 sentence pipeline).

Per sentence, errors / reference length / true positives / hypothesis set size are summed
over the training seeds, so each encoder is represented by all its seeds. The 20 sentences
are resampled (B = 10 000) and the corpus SER and F1 differences are recomputed on the same
resample for both encoders. Usage: encoder_sentences_ci.py [A B]  (run dirs under artifacts/encoders, default vjepa dinov2)
Output: artifacts/encoders/paired_ci_<A>_vs_<B>.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesco.config import Config  # noqa: E402
from lesco.evaluation import compare  # noqa: E402

cfg = Config()
d = cfg.artifacts_dir / "encoders"
A, Bn = (sys.argv[1:3] if len(sys.argv) >= 3 else ("vjepa", "dinov2"))   # run directories to compare
seeds = sorted(int(f.stem.split("seed")[1]) for f in (d / A).glob("evaluation_seed*.json"))


def table(enc):
    T = None
    names, outs = None, {}
    for s in seeds:
        ev = json.loads((d / enc / f"evaluation_seed{s}.json").read_text())
        rows = ev["per_sentence"]
        names = [r["video"] for r in rows]
        m = np.array([[c["errors"], c["ref_len"], c["tp"], len(set(r["confirmed"])), len(set(r["reference"]))]
                      for r in rows for c in [compare(r["reference"], r["confirmed"])]], float)
        T = m if T is None else T + m
        outs[s] = [r["output"] for r in rows]
    return names, T, outs


def corpus(T):
    ser = T[:, 0].sum() / T[:, 1].sum()
    p, r = T[:, 2].sum() / T[:, 3].sum(), T[:, 2].sum() / T[:, 4].sum()
    return ser, 2 * p * r / (p + r)


names, V, outV = table(A)
_, D, outD = table(Bn)
rng = np.random.RandomState(0)
B = 10_000
diffs = []
for _ in range(B):
    ix = rng.randint(0, len(names), len(names))
    (sv, fv), (sd, fd) = corpus(V[ix]), corpus(D[ix])
    diffs.append((sd - sv, fv - fd))
diffs = np.array(diffs)
(sv, fv), (sd, fd) = corpus(V), corpus(D)
res = {"seeds": seeds, "A": A, "B": Bn, A: {"SER": sv, "f1": fv}, Bn: {"SER": sd, "f1": fd},
       "SER_B_minus_A": {"diff": sd - sv, "ci95": list(np.percentile(diffs[:, 0], [2.5, 97.5])),
                                  "p": float((diffs[:, 0] <= 0).mean())},
       "F1_A_minus_B": {"diff": fv - fd, "ci95": list(np.percentile(diffs[:, 1], [2.5, 97.5])),
                                 "p": float((diffs[:, 1] <= 0).mean())}}
res["per_sentence_errors"] = [{"video": n, "ref_len": int(V[i, 1] / len(seeds)),
                               "A_errors": V[i, 0] / len(seeds), "B_errors": D[i, 0] / len(seeds),
                               "A_first_seed": outV[seeds[0]][i], "B_first_seed": outD[seeds[0]][i]}
                              for i, n in enumerate(names)]
(d / f"paired_ci_{A}_vs_{Bn}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
print(f"A = {A}, B = {Bn}, seeds pooled {seeds}: SER A {sv:.3f}  B {sd:.3f}  F1 A {fv:.3f}  B {fd:.3f}")
for k in ("SER_B_minus_A", "F1_A_minus_B"):
    r = res[k]
    print(f"{k}: {r['diff']:+.3f}  95% CI [{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}]  p={r['p']:.4f}")
print(f"\nper sentence (mean errors over seeds): {A} vs {Bn}")
for r in res["per_sentence_errors"]:
    if r["A_errors"] != r["B_errors"]:
        print(f"  {r['video'][:48]:48s} ref {r['ref_len']}  {r['A_errors']:.1f} vs {r['B_errors']:.1f}"
              f"   | {r['A_first_seed']}  ||  {r['B_first_seed']}")
