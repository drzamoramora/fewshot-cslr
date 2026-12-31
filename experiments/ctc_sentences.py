"""Sentence baselines trained on the same synthetic sentences as the served system (Phase A).

All models see the same inputs as ``python -m lesco.system train`` (landmark-only features
hands+zones+2h, standardised with dictionary statistics) and the same synthetic-sentence
generator (lesco/segmenter.py: dictionary signs concatenated with rest, co-articulation,
time stretch and noise). Only the training objective and the decoding change:

  ctc        the same BiLSTM, trained with CTC on the gloss sequence of each synthetic
             sentence (no frame labels); greedy decoding, repeats and blanks collapsed;
  framewise  the served BiLSTM segmenter (frame labels, weighted cross-entropy), decoded by
             per-step argmax and run collapsing only: no temporal verifier, DTW or rules;
  system     the full served recogniser (segmenter + verifier + DTW + rules), for reference.

Evaluated on the 20 LESCO sentences (development set) with the references in
data/sentence_glosses.json; seeds 13, 14, 15.
Output: artifacts/ctc_sentences/{results.json, run.log}
Usage: .venv/bin/python experiments/ctc_sentences.py [--seeds 13 14 15]
"""
import argparse
import json
import math
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.evaluation import compare, load_glosses, summarize  # noqa: E402
from lesco.features import list_sentence_videos, nfc  # noqa: E402
from lesco.pipeline import dedup  # noqa: E402
from lesco.segmenter import BLANK, BiLSTMSegmenter, SignSequence, SyntheticSentences, train_segmenter  # noqa: E402
from lesco.system.features import Featurizer, build_bank, cached_landmarks, system_config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15])
ap.add_argument("--methods", nargs="+", default=["ctc", "framewise", "system"])
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)

base_cfg = system_config()
out_dir = base_cfg.artifacts_dir / "ctc_sentences"
out_dir.mkdir(parents=True, exist_ok=True)
log_f = open(out_dir / "run.log", "w")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_f.write(s + "\n")
    log_f.flush()


bank = build_bank(base_cfg, log=lambda *a: None)
fz = Featurizer.from_config(base_cfg).fit(bank["raw"], bank["actives"])
seqs = [fz(r) for r in bank["raw"]]
labels, actives = list(bank["labels"]), [np.asarray(a, bool) for a in bank["actives"]]
classes = sorted(set(labels))
glosses = load_glosses(base_cfg.glosses_file)
sentences = []
for path in list_sentence_videos(base_cfg.sentences_dir):
    ref = glosses.get(nfc(path.name))
    if ref:
        sentences.append((nfc(path.name), ref["glosses"], fz(fz.raw(cached_landmarks(base_cfg, path)))))
log(f"{len(seqs)} dictionary examples, {len(classes)} signs, {len(sentences)} sentences")


def train_ctc(cfg) -> dict:
    torch.manual_seed(cfg.seed)
    all_classes = [BLANK] + classes
    c2i = {c: i for i, c in enumerate(all_classes)}
    signs = [SignSequence(l, f, a) for l, f, a in zip(labels, seqs, actives)]
    stacked = np.concatenate([s.feats for s in signs])
    mean, std = stacked.mean(0), stacked.std(0) + 1e-6
    gen = SyntheticSentences([SignSequence(s.label, (s.feats - mean) / std, s.active) for s in signs],
                             c2i, cfg.min_signs, cfg.max_signs, cfg.seed)
    model = BiLSTMSegmenter(stacked.shape[1], len(all_classes), cfg.hidden_size, cfg.num_layers, cfg.dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-2)
    spe = math.ceil(cfg.samples_per_epoch / cfg.train_batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=cfg.epochs * spe)
    for _ in range(cfg.epochs):
        model.train()
        for _ in range(spe):
            items = [gen.sample() for _ in range(cfg.train_batch_size)]
            L = torch.tensor([len(x) for x, _ in items])
            X = torch.zeros(len(items), int(L.max()), stacked.shape[1])
            tg, tl = [], []
            for i, (x, y) in enumerate(items):
                X[i, :len(x)] = torch.from_numpy(x)
                runs = [int(v) for j, v in enumerate(y) if v != 0 and (j == 0 or y[j - 1] != v)]
                tg += runs
                tl.append(len(runs))
            logp = F.log_softmax(model(X, L), -1).transpose(0, 1)           # [T, B, C]
            loss = F.ctc_loss(logp, torch.tensor(tg), L, torch.tensor(tl), blank=0, zero_infinity=True)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
    model.eval()
    return {"model": model, "classes": all_classes, "mean": mean, "std": std}


@torch.no_grad()
def greedy(m: dict, x: np.ndarray) -> list[str]:
    xt = torch.from_numpy(((x - m["mean"]) / m["std"]).astype(np.float32))[None]
    ids = m["model"](xt, torch.tensor([len(x)]))[0].argmax(-1).tolist()
    out = [m["classes"][v] for j, v in enumerate(ids) if v != 0 and (j == 0 or ids[j - 1] != v)]
    return dedup(out)


def framewise_model(cfg) -> dict:
    signs = [SignSequence(l, f, a) for l, f, a in zip(labels, seqs, actives)]
    ck = train_segmenter(signs, [], classes, cfg, log=lambda *_: None)
    model = BiLSTMSegmenter(ck["in_dim"], len(ck["classes"]), **ck["hparams"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return {"model": model, "classes": ck["classes"], "mean": ck["mean"], "std": ck["std"]}


def system_outputs(seed: int) -> list[list[str]]:
    from lesco.system.train import train_run
    import shutil
    tmp = out_dir / "runs"
    run = train_run("hands+zones+2h", seed=seed, cv_repeats=5, name="ctcref", runs_dir=tmp, log=lambda *_: None)
    m = json.loads((run / "metrics.json").read_text())
    per = {p["video"]: p["predicted"] for p in m["sentences"]["per_sentence"]}
    shutil.rmtree(run)
    return [per[name] for name, _, _ in sentences]


results = {}
for method in args.methods:
    for seed in args.seeds:
        t0 = time.time()
        cfg = replace(base_cfg, seed=seed)
        if method == "system":
            hyps = system_outputs(seed)
        else:
            m = train_ctc(cfg) if method == "ctc" else framewise_model(cfg)
            hyps = [greedy(m, x) for _, _, x in sentences]
        rows = [{**compare(r, h), "ref": r, "hyp": h} for (_, r, _), h in zip(sentences, hyps)]
        s = summarize(rows)
        results[f"{method} seed {seed}"] = {"method": method, "seed": seed, **{k: s[k] for k in ("SER", "precision", "recall", "f1", "sentence_acc")},
                                            "per_sentence": [(n, h) for (n, _, _), h in zip(sentences, hyps)]}
        log(f"{method:10s} seed {seed}  SER {s['SER']:.3f}  P {s['precision']:.3f}  R {s['recall']:.3f}  "
            f"F1 {s['f1']:.3f}  exact {s['sentence_acc']:.2f}  ({time.time() - t0:.0f}s)")
        (out_dir / "results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
for method in args.methods:
    rows = [v for v in results.values() if v["method"] == method]
    agg = {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows])) for k in ("SER", "f1", "sentence_acc")}
    log(f"{method:10s} mean over {len(rows)} seeds: SER {agg['SER'][0]:.3f}±{agg['SER'][1]:.3f}  "
        f"F1 {agg['f1'][0]:.3f}±{agg['f1'][1]:.3f}  exact {agg['sentence_acc'][0]:.2f}±{agg['sentence_acc'][1]:.2f}")
