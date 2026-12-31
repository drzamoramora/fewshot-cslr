"""GSL: a standard CTC baseline with the same data budget as our method (E30, SI dev only).

Question: with the same training material, does a standard continuous sign language
recognition objective (CTC: the network reads a whole sentence and is trained only with its
gloss sequence) do better than our dictionary method?

Same inputs as our GSL runs: the landmark features of a trained run (its featurizer, fitted
on the dictionary), and the same training sentences, namely those our run cut its dictionary
from (cuts.json: 849 sentences for k = 3, 2,539 for k = 10, of 8,821). Training sets:
  real       those sentences with their gloss sequences (the labels our method also uses);
  synth      synthetic sentences built from the run's dictionary, as the LESCO baseline (E22);
  real+synth both, half of each batch;
  all        all 8,821 SI training sentences (reference: the full-data budget).
Model: the same BiLSTM as our segmenter (2 layers, 192 units), CTC loss, greedy decoding.
Evaluated on SI dev (signer 3) every few epochs; we report the final and the BEST dev WER,
the best being an optimistic (dev-tuned) number for the baseline. The test split is never read.
GSL has only about 300 distinct sentences, repeated by every signer, so most dev sentences
also occur among the training sentences. The WER is therefore also reported separately for
dev sentences whose gloss sequence occurs in the model's training sentences ("seen") and for
the others ("unseen"), and the same split is applied to our frozen method
(artifacts/gsl_final/dev.json) for comparison.

Usage: .venv/bin/python experiments/gsl_ctc.py --run e28_k3_f1_r1 --train real synth real+synth
Output: artifacts/gsl_ctc/<run>_<train>_s<seed>.json and run.log
"""
import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.evaluation import compare, summarize  # noqa: E402
from lesco.pipeline import dedup  # noqa: E402
from lesco.segmenter import BLANK, BiLSTMSegmenter, SignSequence, SyntheticSentences  # noqa: E402
from lesco.system.features import Featurizer  # noqa: E402

GSL = ROOT / "external" / "GSL"
SPLITS = GSL / "meta" / "split" / "GSL_split" / "GSL_continuous"
LM = GSL / "landmarks"

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="GSL run in artifacts/gsl/ (featurizer, dictionary, cuts.json)")
ap.add_argument("--train", nargs="+", default=["real", "synth", "real+synth"],
                choices=["real", "synth", "real+synth", "all"])
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--epochs", type=int, default=60)
ap.add_argument("--eval-every", type=int, default=5)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--threads", type=int, default=8)
args = ap.parse_args()
torch.set_num_threads(args.threads)
run_dir = ROOT / "artifacts" / "gsl" / args.run
out_dir = ROOT / "artifacts" / "gsl_ctc"
out_dir.mkdir(parents=True, exist_ok=True)
log_f = open(out_dir / "run.log", "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_f.write(s + "\n")
    log_f.flush()


def read_split(name):
    rows = []
    for line in (SPLITS / f"gsl_split_SI_{name}.csv").read_text(encoding="utf-8").splitlines():
        p, g = line.split("|")
        folder, sent = p.split("/")[-2:]
        rows.append({"key": f"{folder}/{sent}", "folder": folder, "sent": sent, "glosses": g.split()})
    return rows


_cache: dict = {}


def landmarks(folder, sent):
    if folder not in _cache:
        if len(_cache) > 40:
            _cache.clear()
        _cache[folder] = dict(np.load(LM / f"{folder}.npz"))
    z = _cache[folder]
    return {"hands": z[f"{sent}/hands"].astype(np.float32), "pose": z[f"{sent}/pose"].astype(np.float32),
            "times": z[f"{sent}/times"]}


fz = Featurizer.from_state(torch.load(run_dir / "featurizer.pt", map_location="cpu", weights_only=False))
bank = torch.load(run_dir / "bank.pt", map_location="cpu", weights_only=False)
classes = sorted(set(bank["labels"]))
all_classes = [BLANK] + classes
c2i = {c: i for i, c in enumerate(all_classes)}


def feats(r):
    return fz(fz.raw(landmarks(r["folder"], r["sent"]))).astype(np.float32)


t0 = time.time()
train_rows = read_split("train")
cut_keys = set(json.loads((run_dir / "cuts.json").read_text(encoding="utf-8")))
dev_rows = read_split("dev")
dev = [(r["glosses"], feats(r)) for r in dev_rows]
log(f"[{args.run}] {len(classes)} glosses; {len(cut_keys)} dictionary sentences; {len(dev)} dev sentences "
    f"({time.time() - t0:.0f}s)")


cut_seqs = {tuple(r["glosses"]) for r in train_rows if r["key"] in cut_keys}


def ours_by_subset(seqs):
    """Our frozen method (artifacts/gsl_final/dev.json) on the same seen / unseen split."""
    p = ROOT / "artifacts" / "gsl_final" / "dev.json"
    if not p.exists():
        return
    for name, v in json.loads(p.read_text(encoding="utf-8")).items():
        if v["run"] != args.run:
            continue
        rows = [{**compare(s["ref"], s["hyp"]), "ref": s["ref"], "hyp": s["hyp"]} for s in v["per_sentence"]]
        seen = [r for r in rows if tuple(r["ref"]) in seqs]
        unseen = [r for r in rows if tuple(r["ref"]) not in seqs]
        log(f"[{args.run}] ours ({name}): dev WER {wer(rows):.3f}  seen {wer(seen):.3f} (n={len(seen)})  "
            f"unseen {wer(unseen):.3f} (n={len(unseen)})  [split by the dictionary sentences]")


def to_ids(glosses):
    return [c2i[g] for g in glosses if g in c2i]


def wer(rows):
    return summarize(rows)["SER"] if rows else float("nan")


def evaluate(model, mean, std, seen_seqs):
    """dev WER on all, seen and unseen sentences, and the per-sentence hypotheses."""
    model.eval()
    rows = []
    with torch.no_grad():
        for ref, x in dev:
            xt = torch.from_numpy((x - mean) / std)[None]
            ids = model(xt, torch.tensor([len(x)]))[0].argmax(-1).tolist()
            hyp = dedup([all_classes[v] for j, v in enumerate(ids) if v != 0 and (j == 0 or ids[j - 1] != v)])
            rows.append({**compare(ref, hyp), "ref": ref, "hyp": hyp})
    model.train()
    seen = [r for r in rows if tuple(r["ref"]) in seen_seqs]
    unseen = [r for r in rows if tuple(r["ref"]) not in seen_seqs]
    return {"all": wer(rows), "seen": wer(seen), "unseen": wer(unseen), "n_seen": len(seen),
            "n_unseen": len(unseen)}, [r["hyp"] for r in rows]


def run(train: str):
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    if train == "all":
        real = [(to_ids(r["glosses"]), feats(r)) for r in train_rows]
    elif "real" in train:
        real = [(to_ids(r["glosses"]), feats(r)) for r in train_rows if r["key"] in cut_keys]
    else:
        real = []
    real_seqs = {tuple(r["glosses"]) for r in train_rows
                 if train == "all" or ("real" in train and r["key"] in cut_keys)}
    real = [(y, x) for y, x in real if y and len(x) >= len(y)]
    signs = [SignSequence(l, fz(raw).astype(np.float32), np.asarray(a, bool))
             for l, raw, a in zip(bank["labels"], bank["raw"], bank["actives"])]
    pool = np.concatenate([x for _, x in real] if real else [s.feats for s in signs])
    mean, std = pool.mean(0), pool.std(0) + 1e-6
    gen = None
    if "synth" in train:
        gen = SyntheticSentences([SignSequence(s.label, (s.feats - mean) / std, s.active) for s in signs],
                                 c2i, 2, 5, args.seed)
    real_n = [(y, (x - mean) / std) for y, x in real]
    dim = pool.shape[1]
    model = BiLSTMSegmenter(dim, len(all_classes), 192, 2, 0.3)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    n_items = len(real_n) if real_n else 1500
    spe = max(1, math.ceil(n_items / args.batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * spe)
    hist, best, hyps = [], (9.0, 0), None
    t1 = time.time()
    for ep in range(1, args.epochs + 1):
        order = list(range(len(real_n)))
        rng.shuffle(order)
        for b in range(spe):
            items = []
            if real_n:
                idx = order[b * args.batch:(b + 1) * args.batch] or rng.sample(range(len(real_n)), args.batch)
                n_real = len(idx) if gen is None else max(1, len(idx) // 2)
                items += [(np.asarray(real_n[i][0]), real_n[i][1]) for i in idx[:n_real]]
            if gen is not None:
                need = args.batch - len(items)
                for _ in range(need):
                    x, y = gen.sample()
                    items.append((np.asarray([int(v) for j, v in enumerate(y) if v != 0 and (j == 0 or y[j - 1] != v)]), x))
            L = torch.tensor([len(x) for _, x in items])
            X = torch.zeros(len(items), int(L.max()), dim)
            for i, (_, x) in enumerate(items):
                X[i, :len(x)] = torch.from_numpy(np.asarray(x, np.float32))
            tg = torch.from_numpy(np.concatenate([y for y, _ in items]).astype(np.int64))
            tl = torch.tensor([len(y) for y, _ in items])
            logp = F.log_softmax(model(X, L), -1).transpose(0, 1)
            loss = F.ctc_loss(logp, tg, L, tl, blank=0, zero_infinity=True)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if ep % args.eval_every == 0 or ep == args.epochs:
            w, hyps = evaluate(model, mean, std, real_seqs or cut_seqs)
            hist.append((ep, w))
            best = min(best, (w["all"], ep))
            log(f"  {train:10s} epoch {ep:3d}  loss {loss.item():.3f}  dev WER {w['all']:.3f}  "
                f"seen {w['seen']:.3f} (n={w['n_seen']})  unseen {w['unseen']:.3f} (n={w['n_unseen']})  "
                f"({time.time() - t1:.0f}s)")
    res = {"run": args.run, "train": train, "seed": args.seed, "train_sentences": len(real),
           "final": hist[-1][1], "best_dev_wer": best[0], "best_epoch": best[1], "history": hist,
           "per_sentence": [{"key": r["key"], "ref": r["glosses"], "hyp": h} for r, h in zip(dev_rows, hyps)]}
    (out_dir / f"{args.run}_{train.replace('+', '_')}_s{args.seed}.json").write_text(json.dumps(res, indent=1))
    f = hist[-1][1]
    log(f"[{args.run}] CTC {train}: {len(real)} real sentences, final dev WER {f['all']:.3f} "
        f"(seen {f['seen']:.3f}, unseen {f['unseen']:.3f}), best {best[0]:.3f} (epoch {best[1]})")


ours_by_subset(cut_seqs)
for t in args.train:
    run(t)
