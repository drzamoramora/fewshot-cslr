"""GSL isolated signs, signer-independent: the LESCO verifier vs the published numbers (E26).

Train: isolated training split (signers 1, 2, 4-7). Evaluation: the isolated validation split
(signer 3, 2,331 clips) for any choice; the test split (signer 3, 3,500 clips) only with the
frozen method (--split test). The verifier is lesco.temporal (conv+BiGRU, or the SPOTER-like
transformer) on the landmark features of lesco/system (same featurizer as LESCO), trained on
k clips per gloss (few-shot, the LESCO setting) or on all training clips (the supervised
setting of the published results: I3D 89.74 %, 3D-ResNet 86.23 %, GoogLeNet+TConvs 86.03 % on test).
Output: artifacts/gsl_isolated/results.json (appended), log.txt
Usage: .venv/bin/python experiments/gsl_isolated.py --k 1 3 5 10 all --arch gru spoter
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.system.features import DEFAULT_FEATURES, Featurizer, step_active, system_config  # noqa: E402
from lesco.temporal import TemporalClassifier, train_temporal  # noqa: E402

GSL = ROOT / "external" / "GSL"
LM = GSL / "landmarks_iso"
SPL = GSL / "meta" / "split" / "GSL_split" / "GSL_isolated"
ap = argparse.ArgumentParser()
ap.add_argument("--k", nargs="+", default=["1", "3", "5", "10", "all"])
ap.add_argument("--arch", nargs="+", default=["gru", "spoter"])
ap.add_argument("--split", choices=["val", "test"], default="val")
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--epochs-all", type=int, default=30, help="epochs when training on all clips")
args = ap.parse_args()
torch.set_num_threads(8)
out = ROOT / "artifacts" / "gsl_isolated"
out.mkdir(parents=True, exist_ok=True)
log_f = open(out / "log.txt", "a")


def log(s):
    print(s, flush=True)
    log_f.write(s + "\n")
    log_f.flush()


def rows(name):
    return [l.split("|") for l in (SPL / f"{name}_greek_iso.csv").read_text(encoding="utf-8").splitlines()]


cfg = system_config(DEFAULT_FEATURES, seed=args.seed, possessive_rule=False)
fz0 = Featurizer.from_config(cfg)
_cache = {}


def raw_of(key):
    folder, clip = key.split("/")
    if folder not in _cache:
        _cache.clear()
        _cache[folder] = dict(np.load(LM / f"{folder}.npz"))
    z = _cache[folder]
    lm = {"hands": z[f"{clip}/hands"].astype(np.float32), "pose": z[f"{clip}/pose"].astype(np.float32),
          "times": z[f"{clip}/times"]}
    r = fz0.raw(lm)
    return r, step_active(np.ones(len(lm["times"]), bool))[:len(r)]


t0 = time.time()
train_rows, eval_rows = rows("train"), rows(args.split)
train_raw = {k: raw_of(k) for k, _ in sorted(train_rows)}
eval_raw = [raw_of(k) for k, _ in eval_rows]
log(f"features for {len(train_raw)} training and {len(eval_raw)} {args.split} clips in {time.time() - t0:.0f}s")

by_gloss = defaultdict(list)
for key, g in train_rows:
    by_gloss[g].append(key)


def pick(k):
    if k == "all":
        return [(key, g) for key, g in train_rows]
    rng = np.random.RandomState(args.seed)
    sel = []
    for g in sorted(by_gloss):
        cand = [by_gloss[g][i] for i in rng.permutation(len(by_gloss[g]))]
        picked, signers = [], set()
        for c in cand:
            s = re.search(r"signer(\d+)", c).group(1)
            if s not in signers:
                picked.append(c)
                signers.add(s)
            if len(picked) == int(k):
                break
        for c in cand:
            if len(picked) == int(k):
                break
            if c not in picked:
                picked.append(c)
        sel += [(c, g) for c in picked]
    return sel


res_path = out / "results.json"
results = json.loads(res_path.read_text()) if res_path.exists() else {}
for k in args.k:
    sel = pick(k)
    raws = [train_raw[c][0] for c, _ in sel]
    acts = [train_raw[c][1] for c, _ in sel]
    labels = [g for _, g in sel]
    fz = Featurizer.from_config(cfg).fit(raws, acts)
    seqs = [fz(r) for r in raws]
    ev = [fz(r) for r, _ in eval_raw]
    for arch in args.arch:
        t1 = time.time()
        ck = train_temporal(seqs, acts, labels, cfg, seed=args.seed, arch=arch,
                            epochs=args.epochs_all if k == "all" else 60,
                            max_batch=512 if k == "all" else None)
        clf = TemporalClassifier(ck)
        top1 = top5 = 0
        for x, (_, g) in zip(ev, eval_rows):
            p = clf.probabilities(x)
            order = [clf.classes[j] for j in np.argsort(-p)[:5]]
            top1 += order[0] == g
            top5 += g in order
        n = len(eval_rows)
        r = {"k": k, "arch": arch, "split": args.split, "n_train": len(sel), "top1": top1 / n, "top5": top5 / n,
             "seconds": time.time() - t1}
        results[f"{args.split} k={k} {arch} s{args.seed}"] = r
        res_path.write_text(json.dumps(results, indent=1))
        log(f"{args.split} k={k:>3} {arch:6s}: top-1 {top1 / n:.3f}  top-5 {top5 / n:.3f}  "
            f"({len(sel)} training clips, {r['seconds']:.0f}s)")
