"""GSL external test: the LESCO method with a three-example dictionary (Phase B).

GSL ships no isolated clips and no gloss boundaries (only sentence frame folders and their
gloss sequences), so the dictionary is cut from training-signer sentences:

  1. Selection: for every gloss of the signer-independent (SI) training split, 3 sentences
     that contain it, each from a different training signer, preferring the shortest
     sentences (fewest glosses). Only these <= 3 x 306 sentences are used; their gloss
     sequence is the only label (no frame boundaries).
  2. Cutting: a sentence with k glosses is split into k segments at k-1 cut points chosen by
     dynamic programming: low hand speed at the cuts (the hands slow down between signs),
     segment lengths close to T/k.
  3. Refinement (--refine R rounds): a temporal classifier is trained on the current cuts
     and every selected sentence is re-cut to maximise sum_i log p(gloss_i | segment_i) plus
     the speed term; repeated R times.
  4. The system of lesco/system is then trained exactly as for LESCO from this dictionary:
     featurizer, temporal classifier, BiLSTM segmenter on synthetic sentences, DTW. The
     LESCO-specific possessive rule is switched off.

Evaluation: WER (= SER, edit distance / reference length) of the confirmed glosses on SI dev
(signer 3, for any tuning) or SI test (signer 3, run once with the frozen method).
Output: artifacts/gsl/<tag>/ (run dir usable by SignRecognizer, cuts.json, eval_<split>.json)
--dict isolated (E26) takes the dictionary from the GSL isolated clips instead (from the
dataset's Google Drive; landmarks in external/GSL/landmarks_iso/, experiments/gsl_extract.py
--kind isolated): k clips per gloss from the isolated training split (signers 1, 2, 4-7,
distinct signers first), the whole clip as the active part. Same vocabulary as the sentence
training split (306 glosses). This is the LESCO setting: isolated dictionary, sentences.
--dict truecuts (E27) selects sentences as for "cuts" but cuts them at the annotated gloss
boundaries (external/GSL/gloss_boundaries.json, experiments/gsl_boundaries.py), with the same
context margin: the upper bound of the cutting step.
Usage: .venv/bin/python experiments/gsl_run.py --split dev [--refine 2] [--seed 13] [--tag name]
"""
import argparse
import json
import re
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.evaluation import compare, summarize  # noqa: E402
from lesco.pipeline import dedup  # noqa: E402
from lesco.segmenter import SignSequence, train_segmenter  # noqa: E402
from lesco.system.features import (DEFAULT_FEATURES, TUBELET, Featurizer, hand_speed, n_steps,  # noqa: E402
                                   step_active, system_config)
from lesco.system.recognizer import NearestDTW, SignRecognizer, config_to_dict  # noqa: E402
from lesco.temporal import TemporalClassifier, train_temporal  # noqa: E402

GSL = ROOT / "external" / "GSL"
SPLITS = GSL / "meta" / "split" / "GSL_split" / "GSL_continuous"
LM = GSL / "landmarks"
LM_ISO = GSL / "landmarks_iso"
ISO_SPLITS = GSL / "meta" / "split" / "GSL_split" / "GSL_isolated"

ap = argparse.ArgumentParser()
ap.add_argument("--split", choices=["dev", "test"], default="dev")
ap.add_argument("--refine", type=int, default=0)
ap.add_argument("--refine-folds", type=int, default=1,
                help="cross-fitting folds for refinement: 1 = verifier scores its own training segments (E23)")
ap.add_argument("--refine-weight", type=float, default=1.0, help="weight of the verifier log-probability in the DP")
ap.add_argument("--cuts-only", action="store_true", help="stop after cutting (cut-quality diagnostic)")
ap.add_argument("--per-gloss", type=int, default=3)
ap.add_argument("--seed", type=int, default=13)
ap.add_argument("--features", default=DEFAULT_FEATURES)
ap.add_argument("--margin", type=int, default=4, help="context frames kept on each side of a cut")
ap.add_argument("--limit", type=int, default=0, help="evaluate only the first N sentences (debug)")
ap.add_argument("--tag", default=None)
ap.add_argument("--threads", type=int, default=8)
ap.add_argument("--dict", choices=["cuts", "isolated", "truecuts"], default="cuts",
                help="dictionary from DP cuts of training sentences (E23) or from isolated clips (E26)")
ap.add_argument("--verifier", choices=["gru", "spoter"], default="gru", help="temporal verifier network (E25)")
ap.add_argument("--decode", default=None,
                help="decode.json from experiments/gsl_decode_sweep.py (thresholds chosen on SI dev)")
args = ap.parse_args()
torch.set_num_threads(args.threads)
tag = args.tag or f"{args.features.replace('+', '-')}_k{args.per_gloss}_r{args.refine}_s{args.seed}"
out_dir = ROOT / "artifacts" / "gsl" / tag
out_dir.mkdir(parents=True, exist_ok=True)
log_f = open(out_dir / f"log_{args.split}.txt", "w")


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
        rows.append({"folder": folder, "sent": sent, "glosses": g.split(),
                     "signer": int(re.search(r"signer(\d+)", folder).group(1))})
    return rows


_cache = {}


def landmarks(folder, sent):
    if folder not in _cache:
        _cache.clear() if len(_cache) > 40 else None
        _cache[folder] = dict(np.load(LM / f"{folder}.npz"))
    z = _cache[folder]
    return {"hands": z[f"{sent}/hands"].astype(np.float32), "pose": z[f"{sent}/pose"].astype(np.float32),
            "times": z[f"{sent}/times"], "active": z[f"{sent}/active"]}


# ------------------------------------------------------------------ dictionary
def select(train):
    by_gloss = defaultdict(list)
    for i, r in enumerate(train):
        for g in set(r["glosses"]):
            by_gloss[g].append(i)
    rng = np.random.RandomState(args.seed)
    chosen = {}
    for g in sorted(by_gloss):
        idx = sorted(by_gloss[g], key=lambda i: (len(train[i]["glosses"]), rng.rand()))
        picked, signers = [], set()
        for i in idx:                                   # one sentence per signer first
            if train[i]["signer"] not in signers:
                picked.append(i)
                signers.add(train[i]["signer"])
            if len(picked) == args.per_gloss:
                break
        for i in idx:                                   # fewer signers than examples: fill
            if len(picked) == args.per_gloss:
                break
            if i not in picked:
                picked.append(i)
        chosen[g] = picked
    return chosen


def speed_cost(lm):
    sp = np.nan_to_num(hand_speed(lm["hands"], lm["pose"], 15.0), nan=0.0)
    return sp / (np.percentile(sp, 90) + 1e-6)


def dp_cuts(T, k, cut_cost, seg_score=None, min_len=3, alpha=1.0):
    """k segments of [0, T): minimise sum cut_cost[cuts] + alpha * sum ((len - T/k) / (T/k))^2
    - sum seg_score(i, s, e). Returns boundaries [0, c1, ..., T]."""
    if k == 1 or T < k * min_len:
        return list(np.linspace(0, T, k + 1).round().astype(int))
    L = T / k
    INF = 1e18
    D = np.full((k + 1, T + 1), INF)
    B = np.zeros((k + 1, T + 1), int)
    D[0, 0] = 0.0
    for i in range(1, k + 1):
        for e in range(i * min_len, T - (k - i) * min_len + 1):
            best, arg = INF, 0
            for s in range((i - 1) * min_len, e - min_len + 1):
                if D[i - 1, s] >= INF:
                    continue
                c = D[i - 1, s] + alpha * ((e - s - L) / L) ** 2 + (cut_cost[s] if s > 0 else 0.0)
                if seg_score is not None:
                    c -= seg_score(i - 1, s, e)
                if c < best:
                    best, arg = c, s
            D[i, e], B[i, e] = best, arg
    cuts, e = [T], T
    for i in range(k, 0, -1):
        e = B[i, e]
        cuts.append(e)
    return cuts[::-1]


def build_dictionary(train, chosen, fz_raw):
    """Cut every selected sentence; returns bank entries and the cuts."""
    sents = sorted({i for v in chosen.values() for i in v})
    lms = {i: landmarks(train[i]["folder"], train[i]["sent"]) for i in sents}
    costs = {i: speed_cost(lms[i]) for i in sents}
    cuts = {i: dp_cuts(len(lms[i]["times"]), len(train[i]["glosses"]), costs[i]) for i in sents}
    if args.dict == "truecuts":                 # E27: annotated boundaries, cut at the gap midpoints
        for i in sents:
            fr = BOUNDS[f"{train[i]['folder']}/{train[i]['sent']}"]["frames"]
            T = len(lms[i]["times"])
            inner = [int(round((fr[j][1] + fr[j + 1][0]) / 4)) for j in range(len(fr) - 1)]   # 30 fps -> steps
            cuts[i] = [0] + [min(max(c, 1), T - 1) for c in inner] + [T]

    def entries(cuts):
        labels, raws, acts, keys = [], [], [], []
        for g, idx in chosen.items():
            for i in idx:
                r, b = train[i], cuts[i]
                j = r["glosses"].index(g)
                T = len(lms[i]["times"])
                s, e = b[j], b[j + 1]
                s0, e0 = max(0, s - args.margin), min(T, e + args.margin)
                part = {k: lms[i][k][s0:e0] for k in ("hands", "pose", "times")}
                raw = fz_raw(part)
                fa = np.zeros(e0 - s0, bool)
                fa[s - s0:e - s0] = True
                labels.append(g)
                raws.append(raw)
                acts.append(step_active(fa)[:len(raw)])
                keys.append(f"{r['folder']}/{r['sent']}#{j}")
        return labels, raws, acts, keys

    log(f"  cuts round 0: {cut_quality(cuts, train, sents)}")
    rng = np.random.RandomState(args.seed)
    fold = {i: rng.randint(args.refine_folds) for i in sents}
    mg = int(np.ceil(args.margin / TUBELET))          # score windows with the training context margin
    for rnd in range(args.refine):
        labels, raws, acts, keys = entries(cuts)
        src = []
        key_to_i = {f"{train[i]['folder']}/{train[i]['sent']}": i for i in sents}
        for k in keys:
            src.append(fold[key_to_i[k.split("#")[0]]])
        src = np.array(src)
        new_cuts, changed = dict(cuts), 0
        for f in range(args.refine_folds):
            # cross-fitting: the verifier that re-cuts fold f never saw fold f's segments
            tr = np.flatnonzero(src != f) if args.refine_folds > 1 else np.arange(len(labels))
            fz = Featurizer.from_config(cfg).fit([raws[t] for t in tr], [acts[t] for t in tr])
            clf = TemporalClassifier(train_temporal([fz(raws[t]) for t in tr], [acts[t] for t in tr],
                                                    [labels[t] for t in tr], cfg, seed=args.seed + 100 * rnd + f))
            cidx = {c: n for n, c in enumerate(clf.classes)}
            for i in (i for i in sents if fold[i] == f):
                r, lm = train[i], lms[i]
                T, k = len(lm["times"]), len(r["glosses"])
                F = fz(fz_raw(lm))
                nT = len(F)
                maxS = max(2, int(np.ceil(3.0 * T / k / TUBELET)))
                pairs = [(a, b) for a in range(nT) for b in range(a + 1, min(nT, a + maxS) + 1)]
                lp = clf.log_probabilities_batch([F[max(0, a - mg):min(nT, b + mg)] for a, b in pairs])
                table = {p: n for n, p in enumerate(pairs)}
                gi = [cidx.get(g) for g in r["glosses"]]

                def seg_score(j, s, e):
                    if gi[j] is None:                  # gloss unseen by this fold's verifier: neutral
                        return 0.0
                    a = min(s // TUBELET, nT - 1)
                    n = table.get((a, max(a + 1, min(nT, (e + TUBELET - 1) // TUBELET))))
                    return -50.0 if n is None else args.refine_weight * float(lp[n, gi[j]])

                new = dp_cuts(T, k, costs[i], seg_score, min_len=4)
                changed += new != cuts[i]
                new_cuts[i] = new
        cuts = new_cuts
        log(f"  refinement round {rnd + 1}: {changed}/{len(sents)} sentences re-cut; {cut_quality(cuts, train, sents)}")
    return entries(cuts), {f"{train[i]['folder']}/{train[i]['sent']}": [int(c) for c in cuts[i]] for i in sents}


def cut_quality(cuts, train, sents):
    """Diagnostic only (training sentences): DP cuts vs annotated gloss boundaries, 15 fps frames."""
    errs, ious = [], []
    for i in sents:
        b = BOUNDS_ALL.get(f"{train[i]['folder']}/{train[i]['sent']}")
        if b is None or len(b["frames"]) != len(cuts[i]) - 1:
            continue
        fr, c = b["frames"], cuts[i]
        errs += [abs(c[j + 1] - (fr[j][1] + fr[j + 1][0]) / 4) for j in range(len(fr) - 1)]
        for j, (s, e) in enumerate(fr):
            ts, te, ps, pe = s / 2, e / 2, c[j], c[j + 1]
            inter = max(0.0, min(te, pe) - max(ts, ps))
            ious.append(inter / max(1e-6, max(te, pe) - min(ts, ps)))
    if not errs:
        return "no boundaries"
    errs, ious = np.array(errs), np.array(ious)
    return (f"cut error median {np.median(errs):.2f}, <=2 {np.mean(errs <= 2):.3f}, <=4 {np.mean(errs <= 4):.3f}, "
            f"IoU median {np.median(ious):.2f}, IoU>=0.5 {np.mean(ious >= 0.5):.3f}")


def isolated_dictionary(vocab, fz_raw):
    """k isolated training clips per gloss, distinct signers first (E26)."""
    rows = [l.split("|") for l in (ISO_SPLITS / "train_greek_iso.csv").read_text(encoding="utf-8").splitlines()]
    by_gloss = defaultdict(list)
    for key, g in rows:
        if g in vocab:
            by_gloss[g].append(key)
    rng = np.random.RandomState(args.seed)
    labels, raws, acts, keys = [], [], [], []
    z_cache = {}
    for g in sorted(by_gloss):
        cand = [by_gloss[g][i] for i in rng.permutation(len(by_gloss[g]))]
        picked, signers = [], set()
        for c in cand:
            sg = re.search(r"signer(\d+)", c).group(1)
            if sg not in signers:
                picked.append(c)
                signers.add(sg)
            if len(picked) == args.per_gloss:
                break
        for c in cand:
            if len(picked) == args.per_gloss:
                break
            if c not in picked:
                picked.append(c)
        for c in picked:
            folder, clip = c.split("/")
            if folder not in z_cache:
                z_cache = {folder: dict(np.load(LM_ISO / f"{folder}.npz"))}
            z = z_cache[folder]
            lm = {"hands": z[f"{clip}/hands"].astype(np.float32), "pose": z[f"{clip}/pose"].astype(np.float32),
                  "times": z[f"{clip}/times"]}
            raw = fz_raw(lm)
            labels.append(g)
            raws.append(raw)
            acts.append(step_active(np.ones(len(lm["times"]), bool))[:len(raw)])
            keys.append(c)
    n_sig = np.mean([len({re.search(r"signer(\d+)", k).group(1) for k, l in zip(keys, labels) if l == g})
                     for g in by_gloss])
    return (labels, raws, acts, keys), n_sig


# ------------------------------------------------------------------ main
t0 = time.time()
BOUNDS = {}
_bf = GSL / "gloss_boundaries.json"
BOUNDS_ALL = json.loads(_bf.read_text(encoding="utf-8")) if _bf.exists() else {}   # diagnostics only
if args.dict == "truecuts":
    BOUNDS = json.loads((GSL / "gloss_boundaries.json").read_text(encoding="utf-8"))
decode = {}
if args.decode:
    b = json.loads(Path(args.decode).read_text())["best"]
    decode = {k: b[k] for k in ("min_confidence", "confirm_threshold", "min_segment_steps", "blank_scale") if k in b}
cfg = system_config(args.features, seed=args.seed, possessive_rule=False, verifier_arch=args.verifier, **decode)
train, evalset = read_split("train"), read_split(args.split)
if args.dict == "truecuts":                     # only training sentences with annotated boundaries
    train = [r for r in train if f"{r['folder']}/{r['sent']}" in BOUNDS]
if args.limit:
    evalset = evalset[:args.limit]
fz0 = Featurizer.from_config(cfg)
if args.dict == "isolated":
    vocab = {g for r in train for g in r["glosses"]}
    (labels, raws, acts, keys), n_sig = isolated_dictionary(vocab, fz0.raw)
    log(f"{len(set(labels))} glosses, {len(labels)} isolated dictionary clips; {n_sig:.2f} signers per gloss on average")
else:
    chosen = select(train)
    n_sig = np.mean([len({train[i]["signer"] for i in v}) for v in chosen.values()])
    log(f"{len(chosen)} glosses, {sum(map(len, chosen.values()))} dictionary examples from "
        f"{len({i for v in chosen.values() for i in v})} training sentences; {n_sig:.2f} signers per gloss on average")
    (labels, raws, acts, keys), cuts = build_dictionary(train, chosen, fz0.raw)
    (out_dir / "cuts.json").write_text(json.dumps(cuts, ensure_ascii=False))
    if args.cuts_only:
        log(f"cuts only ({time.time() - t0:.0f}s)")
        sys.exit(0)

fz = Featurizer.from_config(cfg).fit(raws, acts)
seqs = [fz(x) for x in raws]
log("training the temporal classifier and the segmenter ...")
temporal = train_temporal(seqs, acts, labels, cfg)
seg = train_segmenter([SignSequence(l, f, a) for l, f, a in zip(labels, seqs, acts)], [], sorted(set(labels)), cfg,
                      log=lambda *_: None)
torch.save(temporal, out_dir / "sign_classifier.pt")
torch.save(seg, out_dir / "segmenter.pt")
torch.save(fz.state(), out_dir / "featurizer.pt")
torch.save({"labels": labels, "keys": keys, "paths": keys, "spans": [(0, 0)] * len(keys), "raw": raws,
            "actives": acts}, out_dir / "bank.pt")
info = {"id": tag, "features": args.features, "config": config_to_dict(cfg),
        "dtw_tau": NearestDTW(seqs, acts, labels, sorted(set(labels))).tau,
        "isolated": {"weight": 1.0, "reject_threshold": 0.0}, "dataset": "GSL SI",
        "args": vars(args), "decode": decode}
(out_dir / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=float))
log(f"dictionary + models ready ({time.time() - t0:.0f}s); evaluating SI {args.split} ({len(evalset)} sentences) ...")

rec = SignRecognizer(out_dir)
rows, rows_all, per = [], [], []
t1 = time.time()
for n, r in enumerate(evalset, 1):
    lm = landmarks(r["folder"], r["sent"])
    feats, times = rec.features(lm)
    segs = rec.transcribe_steps(feats, times)
    hyp = dedup([s["label"] for s in segs if s["status"] == "confirmed"])
    hyp_all = dedup([s["label"] for s in segs])
    rows.append({**compare(r["glosses"], hyp), "ref": r["glosses"], "hyp": hyp})
    rows_all.append({**compare(r["glosses"], hyp_all), "ref": r["glosses"], "hyp": hyp_all})
    per.append({"key": f"{r['folder']}/{r['sent']}", "ref": r["glosses"], "hyp": hyp, "hyp_all": hyp_all})
    if n % 100 == 0:
        log(f"  {n}/{len(evalset)}  running WER {summarize(rows)['SER']:.3f}")
c, u = summarize(rows), summarize(rows_all)
res = {"split": args.split, "n": len(rows), "confirmed": c, "confirmed_and_uncertain": u,
       "seconds_per_sentence": (time.time() - t1) / max(len(rows), 1), "per_sentence": per}
(out_dir / f"eval_{args.split}.json").write_text(json.dumps(res, indent=1, ensure_ascii=False, default=float))
log(f"SI {args.split}: WER {c['SER']:.3f}  P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1']:.3f}  "
    f"exact {c['sentence_acc']:.3f} | with uncertain: WER {u['SER']:.3f}  ({time.time() - t0:.0f}s total)")
