"""Train, evaluate and register one run of the landmark-only recogniser.

Steps (``train_run``):
 1. Dictionary bank: MediaPipe landmarks + motion masks for every LESCO-Signs example
    (cached; only new or changed videos are processed).
 2. Isolated-sign cross-validation: stratified 3-fold (one example per class held out),
    repeated ``cv_repeats`` times with shuffled folds (the protocol of
    experiments/isolated_cv.py). Per held-out video: temporal-classifier probabilities and
    DTW probabilities against the training fold only. From these predictions:
      - the fusion weight w (score = w * temporal + (1 - w) * DTW) with the best mean of
        top-1 and top-3 (the demo shows the 3 most similar signs);
      - the rejection threshold: a top-1 is shown only where it is more often right than
        wrong (maximises correct - wrong accepted predictions);
      - top-1 / top-3 / macro-F1 for temporal, DTW and the fusion, confusion pairs.
    Both values are chosen on these pooled CV predictions, so the fused scores at the
    chosen values are slightly optimistic (the report says so).
 3. Final models on all examples: temporal sign classifier and BiLSTM segmenter
    (synthetic sentences, as ``python -m lesco train --no-holdout``).
 4. Sentence evaluation on LESCO-Sentences with the references in
    data/sentence_glosses.json: SER, precision, recall, F1, exact sentences (confirmed signs).
 5. Live motion gate (see lesco/system/live.py): how many dictionary signs pass it, and how
    many "hands visible but not signing" windows pass it.
 6. Everything is written to runs/<id>/ (models, bank, featurizer, run.json, metrics.json,
    report.md).
"""
from __future__ import annotations

import json
import platform
import time
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from ..config import PROJECT_ROOT, Config
from ..evaluation import compare, load_glosses, summarize
from ..features import list_sentence_videos, nfc
from ..pipeline import dedup, softmax_neg
from ..segmenter import SignSequence, train_segmenter
from ..temporal import TemporalClassifier, _active_span, train_temporal
from .features import Featurizer, build_bank, cached_landmarks, hand_speed, system_config
from .live import GATE, motion_gate
from .recognizer import NearestDTW, SignRecognizer, config_to_dict

RUNS_DIR = PROJECT_ROOT / "runs"
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]


# ------------------------------------------------------------------ helpers
def _make_folds(y: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    fold = np.empty(len(y), int)
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        fold[rng.permutation(idx)] = np.arange(len(idx)) % 3
    return fold


def _macro_f1(y: np.ndarray, pred: np.ndarray, K: int) -> float:
    f1 = []
    for k in range(K):
        tp = np.sum((pred == k) & (y == k))
        p = tp / max(np.sum(pred == k), 1)
        r = tp / max(np.sum(y == k), 1)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1))


def _mean_std(v) -> dict:
    return {"mean": float(np.mean(v)), "std": float(np.std(v))}


# ------------------------------------------------------- isolated-sign CV
def isolated_cv(cfg: Config, seqs, actives, labels, repeats: int, log=print) -> dict:
    classes = sorted(set(labels))
    K, N = len(classes), len(labels)
    y = np.array([classes.index(l) for l in labels])
    PT = np.zeros((repeats, N, K), np.float32)
    PD = np.zeros((repeats, N, K), np.float32)
    for r in range(repeats):
        fold = _make_folds(y, np.random.RandomState(100 + r))
        for k in range(3):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            ck = train_temporal([seqs[i] for i in tr], [actives[i] for i in tr], [labels[i] for i in tr],
                                cfg, seed=cfg.seed + 10 * r + k)
            clf = TemporalClassifier(ck)
            ot = [clf.classes.index(c) if c in clf.classes else None for c in classes]
            tr_labels = [labels[i] for i in tr]
            tr_classes = sorted(set(tr_labels))
            dtw = NearestDTW([seqs[i] for i in tr], [actives[i] for i in tr], tr_labels, tr_classes)
            for i in te:
                s, e = _active_span(actives[i])
                x = seqs[i][s:e]
                pt = clf.probabilities(x)
                pd = dtw.probabilities(x)
                PT[r, i] = [pt[j] if j is not None else 0.0 for j in ot]
                PD[r, i] = [pd[tr_classes.index(c)] if c in tr_classes else 0.0 for c in classes]
        log(f"  CV repetition {r + 1}/{repeats}: temporal top-1 {np.mean(PT[r].argmax(1) == y):.3f}, "
            f"DTW top-1 {np.mean(PD[r].argmax(1) == y):.3f}")

    def scores(w):
        return w * PT + (1 - w) * PD

    def method_metrics(S):
        reps = []
        for r in range(repeats):
            pred = S[r].argmax(1)
            top3 = np.argsort(-S[r], 1)[:, :3]
            reps.append({"top1": float(np.mean(pred == y)),
                         "top3": float(np.mean([y[i] in top3[i] for i in range(N)])),
                         "macro_f1": _macro_f1(y, pred, K)})
        return {k: _mean_std([x[k] for x in reps]) for k in ("top1", "top3", "macro_f1")}

    sweep = {w: method_metrics(scores(w)) for w in WEIGHTS}
    crit = {w: (sweep[w]["top1"]["mean"] + sweep[w]["top3"]["mean"]) / 2 for w in WEIGHTS}
    w_best = max(WEIGHTS, key=lambda w: (round(crit[w], 6), w))
    S = scores(w_best)

    # rejection threshold: accept the top-1 where it is more often right than wrong
    top = S.max(2).ravel()
    ok = (S.argmax(2) == y[None]).ravel()
    order = np.argsort(-top)
    gain = np.cumsum(np.where(ok[order], 1, -1))
    cut = int(np.argmax(gain))
    thr = float(top[order[cut]]) if gain[cut] > 0 else 0.0
    acc_mask = top >= thr
    curve = []
    for t in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        m = top >= t
        curve.append({"threshold": t, "coverage": float(m.mean()),
                      "precision": float(ok[m].mean()) if m.any() else None})

    cm = np.zeros((K, K), int)
    for r in range(repeats):
        for i, p in enumerate(S[r].argmax(1)):
            cm[y[i], p] += 1
    conf = sorted(((int(cm[a, b]), classes[a], classes[b]) for a in range(K) for b in range(K)
                   if a != b and cm[a, b]), reverse=True)[:15]
    per_class = {c: float(cm[k, k] / max(cm[k].sum(), 1)) for k, c in enumerate(classes)}
    return {
        "protocol": f"stratified 3-fold x {repeats} repetitions, {N} videos, {K} classes",
        "chance_top1": 1 / K,
        "temporal": method_metrics(PT), "dtw": method_metrics(PD), "fused": method_metrics(S),
        "weight": w_best, "weight_criterion": "mean of top-1 and top-3",
        "weight_sweep": {str(w): {"top1": sweep[w]["top1"]["mean"], "top3": sweep[w]["top3"]["mean"]} for w in WEIGHTS},
        "reject_threshold": thr,
        "at_threshold": {"coverage": float(acc_mask.mean()), "precision": float(ok[acc_mask].mean())},
        "coverage_curve": curve,
        "per_class_recall": per_class,
        "top_confusions": [{"true": t, "pred": p, "count": c} for c, t, p in conf],
        "note": "weight and threshold chosen on these pooled CV predictions (fused numbers slightly optimistic)",
    }


# --------------------------------------------------------- sentence metrics
def evaluate_sentences(rec: SignRecognizer, cfg: Config, log=print) -> dict:
    glosses = load_glosses(cfg.glosses_file)
    rows, rows_all, per = [], [], []
    t_total = 0.0
    for path in list_sentence_videos(cfg.sentences_dir):
        ref = glosses.get(nfc(path.name))
        if not ref:
            continue
        lm = cached_landmarks(cfg, path)
        t0 = time.time()
        feats, times = rec.features(lm)
        segs = rec.transcribe_steps(feats, times)
        t_total += time.time() - t0
        hyp = dedup([s["label"] for s in segs if s["status"] == "confirmed"])
        hyp_all = [s["label"] for s in segs]
        r = ref["glosses"]
        rows.append({**compare(r, hyp), "ref": r, "hyp": hyp})
        rows_all.append({**compare(r, hyp_all), "ref": r, "hyp": hyp_all})
        per.append({"video": nfc(path.name), "reference": r, "predicted": hyp,
                    "errors": rows[-1]["errors"], "verified": ref.get("verified", False)})
        log(f"  {'OK ' if hyp == r else '   '} {nfc(path.stem)[:48]:48s} {' '.join(hyp).upper()}")
    if not rows:
        return {}
    return {"confirmed": summarize(rows), "confirmed_and_uncertain": summarize(rows_all),
            "per_sentence": per, "seconds_per_sentence": t_total / len(rows)}


# ---------------------------------------------------------- live motion gate
def evaluate_gate(cfg: Config, bank: dict, log=print) -> dict:
    """Dictionary signs that the live motion gate would drop (false rejections), and
    1-s windows with a hand visible above the rest line but outside the sign (rest before /
    after it) that it would let through (proxy for false triggers)."""
    from ..hands import load_hands_cache
    from .features import build_active_cache
    hc = load_hands_cache(cfg)["videos"]
    ac = build_active_cache(cfg, [(k, Path(p), s, e) for k, p, (s, e) in
                                  zip(bank["keys"], bank["paths"], bank["spans"])])["videos"]
    passed, neg_total, neg_pass = [], 0, 0
    for k in bank["keys"]:
        r = hc[k]
        T = len(r["times"])
        a = np.asarray(ac[k]["frames"], bool)
        a = np.concatenate([a, np.zeros(max(0, T - len(a)), bool)])[:T]
        sp = hand_speed(r["hands"], r["pose"], cfg.target_fps)
        passed.append(motion_gate(sp[a], cfg.target_fps))
        rest = np.flatnonzero(~a)
        for chunk in np.split(rest, np.flatnonzero(np.diff(rest) > 1) + 1):
            if len(chunk) >= 15 and not np.all(np.isnan(r["hands"][chunk, :, 0, 0])):
                neg_total += 1
                neg_pass += motion_gate(sp[chunk[:15]], cfg.target_fps)
    out = {"gate": GATE, "dictionary_signs_passing": float(np.mean(passed)),
           "rest_windows": neg_total, "rest_windows_passing": neg_pass / max(neg_total, 1)}
    log(f"  motion gate: {out['dictionary_signs_passing']:.1%} of dictionary signs pass; "
        f"{neg_pass}/{neg_total} rest windows with a visible hand pass")
    return out


# ------------------------------------------------------------------- report
def _report(info: dict) -> str:
    m = info["metrics"]
    iso, sen = m["isolated"], m.get("sentences", {})
    f = lambda d: f"{d['mean']:.3f} ± {d['std']:.3f}"
    L = [f"# Run {info['id']}", "", f"- created: {info['created']}", f"- features: `{info['features']}`",
         f"- dictionary: {info['dataset']['n_examples']} examples, {info['dataset']['n_signs']} signs",
         f"- seed: {info['config']['seed']}", "", "## Isolated signs (cross-validation)", "",
         iso["protocol"] + f"; chance {iso['chance_top1']:.3f}", "",
         "| scorer | top-1 | top-3 | macro-F1 |", "|---|---|---|---|"]
    for k, name in (("temporal", "temporal classifier"), ("dtw", "DTW nearest example"),
                    ("fused", f"fused (w = {iso['weight']})")):
        L.append(f"| {name} | {f(iso[k]['top1'])} | {f(iso[k]['top3'])} | {f(iso[k]['macro_f1'])} |")
    a = iso["at_threshold"]
    L += ["", f"Rejection threshold {iso['reject_threshold']:.3f}: {a['coverage']:.1%} of signs get an answer, "
          f"{a['precision']:.1%} of those are right. ({iso['note']})", ""]
    if sen:
        c, u = sen["confirmed"], sen["confirmed_and_uncertain"]
        L += ["## Sentences (LESCO-Sentences)", "", "| output | SER | precision | recall | F1 | exact |",
              "|---|---|---|---|---|---|",
              f"| confirmed | {c['SER']:.3f} | {c['precision']:.3f} | {c['recall']:.3f} | {c['f1']:.3f} | "
              f"{round(c['sentence_acc'] * c['sentences'])}/{c['sentences']} |",
              f"| confirmed + uncertain | {u['SER']:.3f} | {u['precision']:.3f} | {u['recall']:.3f} | {u['f1']:.3f} | "
              f"{round(u['sentence_acc'] * u['sentences'])}/{u['sentences']} |", "",
              f"{sen['seconds_per_sentence']:.3f} s per sentence (after landmark extraction).", ""]
    g = m.get("live_gate")
    if g:
        L += ["## Live motion gate", "", f"{g['dictionary_signs_passing']:.1%} of dictionary signs pass; "
              f"{g['rest_windows_passing']:.1%} of {g['rest_windows']} rest windows with a visible hand pass.", ""]
    return "\n".join(L)


# ---------------------------------------------------------------- train run
def train_run(features: str, seed: int = 13, cv_repeats: int = 5, name: str | None = None,
              runs_dir: Path = RUNS_DIR, log=print, **cfg_overrides) -> Path:
    t_start = time.time()
    cfg = system_config(features, seed=seed, **cfg_overrides)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + f"_{name or features.replace('+', '-')}_s{seed}"
    run_dir = runs_dir / run_id
    log(f"== Run {run_id}")

    bank = build_bank(cfg, log)
    feat = Featurizer.from_config(cfg).fit(bank["raw"], bank["actives"])
    seqs = [feat(h) for h in bank["raw"]]
    labels, actives = bank["labels"], bank["actives"]

    log(f"Isolated-sign cross-validation ({cv_repeats} repetitions) ...")
    iso = isolated_cv(cfg, seqs, actives, labels, cv_repeats, log)
    log(f"  fused top-1 {iso['fused']['top1']['mean']:.3f} (w = {iso['weight']}), "
        f"top-3 {iso['fused']['top3']['mean']:.3f}; reject below {iso['reject_threshold']:.3f}")

    gate_bank = bank
    if cfg.realign_rounds > 0:                  # E28; isolated CV above keeps the motion-mask spans
        from .realign import realign_actives, step_speed_cost
        from .features import TUBELET
        costs = [step_speed_cost(sp, len(f), TUBELET) for sp, f in zip(bank["speed"], seqs)]
        for rnd in range(cfg.realign_rounds):
            actives = realign_actives(seqs, actives, labels, costs, cfg, cfg.realign_window,
                                      seed=cfg.seed + 100 * (rnd + 1), log=log)
        feat = Featurizer.from_config(cfg).fit(bank["raw"], actives)
        seqs = [feat(h) for h in bank["raw"]]
        bank = {**bank, "actives": actives}

    log("Training the final temporal classifier and the BiLSTM segmenter on all examples ...")
    run_dir.mkdir(parents=True, exist_ok=True)
    temporal = train_temporal(seqs, actives, labels, cfg)
    sign_seqs = [SignSequence(l, f, a) for l, f, a in zip(labels, seqs, actives)]
    seg = train_segmenter(sign_seqs, [], sorted(set(labels)), cfg, log=lambda *_: None)
    torch.save(temporal, run_dir / "sign_classifier.pt")
    torch.save(seg, run_dir / "segmenter.pt")
    torch.save(feat.state(), run_dir / "featurizer.pt")
    torch.save({k: bank[k] for k in ("labels", "keys", "paths", "spans", "raw", "actives")}, run_dir / "bank.pt")

    dtw_tau = NearestDTW(seqs, actives, labels, sorted(set(labels))).tau
    info = {"id": run_id, "created": datetime.now().isoformat(timespec="seconds"), "features": features,
            "config": config_to_dict(cfg), "dtw_tau": dtw_tau,
            "isolated": {"weight": iso["weight"], "reject_threshold": iso["reject_threshold"]},
            "dataset": {"n_examples": len(labels), "n_signs": len(set(labels)),
                        "per_sign": dict(sorted(Counter(labels).items())), "skipped": bank["skipped"]},
            "environment": {"python": platform.python_version(), "torch": torch.__version__}}
    (run_dir / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=float))

    log("Sentence evaluation ...")
    rec = SignRecognizer(run_dir)
    sen = evaluate_sentences(rec, cfg, log)
    if sen:
        c = sen["confirmed"]
        log(f"  SER {c['SER']:.3f}  P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1']:.3f}  "
            f"exact {round(c['sentence_acc'] * c['sentences'])}/{c['sentences']}")
    gate = evaluate_gate(cfg, gate_bank, log)

    metrics = {"isolated": iso, "sentences": sen, "live_gate": gate,
               "train_seconds": round(time.time() - t_start, 1)}
    info["metrics"] = {
        "isolated_top1": iso["fused"]["top1"]["mean"], "isolated_top3": iso["fused"]["top3"]["mean"],
        "isolated_macro_f1": iso["fused"]["macro_f1"]["mean"],
        "sentence_ser": sen["confirmed"]["SER"] if sen else None,
        "sentence_f1": sen["confirmed"]["f1"] if sen else None,
        "sentence_exact": sen["confirmed"]["sentence_acc"] if sen else None,
    }
    info["live"] = gate
    (run_dir / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=float))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=float))
    (run_dir / "report.md").write_text(_report({**info, "metrics": metrics}), encoding="utf-8")
    log(f"Saved {run_dir}  ({metrics['train_seconds']:.0f} s)")
    return run_dir


def reevaluate(run_dir: Path, log=print) -> dict:
    """Sentence metrics of an existing run again (e.g. after adding sentence videos or
    correcting references). Updates run.json, metrics.json and report.md."""
    rec = SignRecognizer(run_dir)
    sen = evaluate_sentences(rec, rec.cfg, log)
    info = json.loads((run_dir / "run.json").read_text())
    metrics = json.loads((run_dir / "metrics.json").read_text())
    metrics["sentences"] = sen
    if sen:
        info["metrics"].update(sentence_ser=sen["confirmed"]["SER"], sentence_f1=sen["confirmed"]["f1"],
                               sentence_exact=sen["confirmed"]["sentence_acc"])
    (run_dir / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=float))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=float))
    (run_dir / "report.md").write_text(_report({**info, "metrics": metrics}), encoding="utf-8")
    return sen
