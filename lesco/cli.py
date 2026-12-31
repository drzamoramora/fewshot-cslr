"""Console application: LESCO (Costa Rican Sign Language) -> Spanish glosses.

Usage:  python -m lesco <command> [options]      (no command -> interactive menu)
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .config import Config

BANNER = r"""
 _     _____ ____   ____ ___         _ _____ ____   _
| |   | ____/ ___| / ___/ _ \       | | ____|  _ \ / \
| |   |  _| \___ \| |  | | | |_____ | |  _| | |_) / _ \
| |___| |___ ___) | |__| |_| |_____| |_| |___|  __/ ___ \
|_____|_____|____/ \____\___/      \___/|_____|_| /_/   \_\
  Costa Rican Sign Language recognition with V-JEPA 2.1 + BiLSTM
"""


# ----------------------------------------------------------------------- helpers
def _encoder(cfg: Config):
    from .encoder import JepaEncoder
    print(f"Loading {cfg.model_id} on {cfg.device} ...")
    return JepaEncoder(cfg)


def _rule(title: str = ""):
    print(f"\n── {title} " + "─" * max(0, 70 - len(title)))


def _fmt_t(t: float) -> str:
    return f"{int(t // 60):02d}:{t % 60:05.2f}"


# ---------------------------------------------------------------------- commands
def cmd_embed_signs(cfg: Config, args):
    from .features import build_sign_bank
    build_sign_bank(cfg, _encoder(cfg))


def cmd_embed_sentences(cfg: Config, args):
    from .features import build_sentence_cache
    build_sentence_cache(cfg, _encoder(cfg))


from .pipeline import active_mean as _active_mean          # noqa: E402
from .pipeline import bank_and_norm as _bank_and_norm      # noqa: E402
from .pipeline import dedup as _dedup                      # noqa: E402
from .pipeline import gloss_text as _gloss_text            # noqa: E402
from .pipeline import sentence_feats as _sentence_feats    # noqa: E402


def cmd_eval_signs(cfg: Config, args):
    from .classifier import leave_one_out
    bank, norm = _bank_and_norm(cfg)
    labels = bank["labels"]
    n_cls = len(set(labels))
    print(f"Signer clusters (label-free, by appearance): sizes {np.bincount(norm.assign).tolist()}")
    _rule("Isolated-sign leave-one-video-out (prototype / cosine)")
    variants = [
        ("clip emb, global centring", np.asarray(bank["clip_emb"]), True),
        ("clip emb, signer-normalised", norm.bank_clip(bank), False),
        ("dense active steps, signer-normalised", _active_mean(norm.bank_seqs(bank), bank["seq_active"]), False),
    ]
    results = {}
    for name, e, center in variants:
        res = leave_one_out(e, labels, center=center)
        results[name] = res
        print(f"  {name:40s} top-1 {res['top1']:.3f}   top-3 {res['top3']:.3f}   "
              f"(n={res['n']}, {n_cls} classes, chance {1 / n_cls:.3f})")
    res = results["clip emb, signer-normalised"]
    if args.verbose and res["confusions"]:
        print("\nMisclassified (true -> predicted, cosine):")
        for t, p, s in res["confusions"]:
            print(f"  {t:16s} -> {p:16s} {s:.3f}")
    print("\nPer-class top-1 (signer-normalised clip emb):")
    items = sorted(res["per_class"].items(), key=lambda kv: -kv[1])
    for i in range(0, len(items), 4):
        print("  " + "   ".join(f"{k:15s} {v:.2f}" for k, v in items[i:i + 4]))


def cmd_classify(cfg: Config, args):
    """Classify an isolated sign clip (or a [start, end] slice of any video)."""
    from .classifier import PrototypeClassifier
    from .video import read_video
    bank, norm = _bank_and_norm(cfg)
    clf = PrototypeClassifier(center=False).fit(norm.bank_clip(bank), bank["labels"])
    enc = _encoder(cfg)
    video = read_video(args.video, cfg.resolution, cfg.resize_mode, cfg.target_fps,
                       start=args.start, end=args.end)
    if video.duration > 3.0 and args.start is None:
        print(f"[note] {Path(args.video).name} lasts {video.duration:.1f} s. `classify` treats the whole "
              "video as ONE sign; for sentences use `transcribe --timeline` (or --start/--end).")
    emb, app = enc.clip_embedding(video.frames)
    preds = clf.predict(norm.clip(emb, app)[None], top_k=args.top_k)[0]
    _rule(f"Top-{args.top_k} for {Path(args.video).name}  (signer cluster {norm.signer_of(app)})")
    for i, p in enumerate(preds, 1):
        print(f"  {i}. {p.label:18s} cosine {p.score:.3f}")


def _train_temporal(cfg: Config, seqs, loc_aug=None):
    """Temporal sign classifier (segment verifier) on the whole dictionary."""
    import torch
    from .pipeline import hand_signature
    from .temporal import train_temporal
    print("Training the temporal sign classifier on the dictionary ...")
    ck = train_temporal([s.feats for s in seqs], [s.active for s in seqs], [s.label for s in seqs], cfg,
                        loc_aug=loc_aug)
    ck["signature"] = cfg.encoder_signature()
    ck["hands"] = hand_signature(cfg)
    torch.save(ck, cfg.temporal_path)
    print(f"Saved temporal sign classifier -> {cfg.temporal_path}")


def cmd_train(cfg: Config, args):
    import torch
    from .segmenter import SignSequence, train_segmenter
    bank, norm = _bank_and_norm(cfg)
    from .pipeline import FeatureSet, hand_signature
    fs = FeatureSet(cfg, bank, norm)
    seqs = [SignSequence(l, f, a) for l, f, a in zip(bank["labels"], fs.bank_seqs, bank["seq_active"])]
    loc_aug = None
    if cfg.use_hands:
        print(f"Hand channel on (weight {cfg.hand_weight}): input dim {seqs[0].feats.shape[1]}")
        loc_aug = fs.hands.location_aug(fs.jepa[0].shape[1] if cfg.use_visual else 0, cfg.loc_jitter)
        if loc_aug:
            print(f"Location jitter: sigma {cfg.loc_jitter} shoulder widths per sign")
    classes = sorted(set(bank["labels"]))

    _train_temporal(cfg, seqs, loc_aug)

    if cfg.ensemble or args.ensemble:
        # one model per held-out signer (label-free signer clusters); the held-out signer
        # is used for early stopping, and the members are averaged at inference time
        members, folds = [], []
        for c in range(cfg.n_signers):
            train = [s for s, a in zip(seqs, norm.assign) if a != c]
            val = [s for s, a in zip(seqs, norm.assign) if a == c]
            _rule(f"Fold {c + 1}/{cfg.n_signers}: held-out signer cluster {c} "
                  f"(train {len(train)}, val {len(val)})")
            ck = train_segmenter(train, val, classes, cfg,
                                 log=(print if args.verbose else (lambda *_: None)), loc_aug=loc_aug)
            print(f"  best epoch {ck['best_epoch']}, held-out signer frame-acc {ck['val_acc']:.3f}")
            members.append(ck)
            folds.append({"signer": c, "best_epoch": ck["best_epoch"], "val_acc": ck["val_acc"]})
        torch.save({"members": members, "folds": folds, "signature": cfg.encoder_signature(),
                    "hands": hand_signature(cfg)},
                   cfg.segmenter_path)
        print(f"Saved {len(members)}-model ensemble -> {cfg.segmenter_path}  "
              f"(mean held-out frame-acc {np.mean([f['val_acc'] for f in folds]):.3f})")
        return

    if args.holdout:
        last = {}
        for i, s in enumerate(seqs):
            last[s.label] = i
        val_idx = set(last.values())
        train = [s for i, s in enumerate(seqs) if i not in val_idx]
        val = [s for i, s in enumerate(seqs) if i in val_idx]
        print(f"Training on {len(train)} sign videos, validating on {len(val)} (held-out example per class)")
    else:
        train, val = seqs, []
        print(f"Training on all {len(train)} sign videos (no validation)")
    ckpt = train_segmenter(train, val, classes, cfg, loc_aug=loc_aug)
    ckpt["loc_jitter"] = cfg.loc_jitter
    ckpt["signature"] = cfg.encoder_signature()
    ckpt["hands"] = hand_signature(cfg)
    torch.save(ckpt, cfg.segmenter_path)
    print(f"Saved segmenter -> {cfg.segmenter_path}"
          + (f"  (best epoch {ckpt['best_epoch']}, val frame-acc {ckpt['val_acc']:.3f})" if val else ""))


def _print_timeline(probs: np.ndarray, times: np.ndarray, classes: list[str],
                    every: int = 3, top_k: int = 3, smooth: int = 3):
    """What the BiLSTM believes over time: top-k classes every ``every`` steps (~0.4 s)."""
    if smooth > 1:
        k = np.ones(smooth) / smooth
        probs = np.stack([np.convolve(probs[:, c], k, mode="same") for c in range(probs.shape[1])], 1)
    print("  Timeline (top classes every ~0.4 s; '·' = pause / transition):")
    last_blank = False
    for i in range(0, len(probs), every):
        p = probs[i:i + every].mean(0)
        order = np.argsort(-p)[:top_k]
        if classes[order[0]] == "<blank>":
            if not last_blank:
                print(f"    {_fmt_t(times[i])}  ·")
            last_blank = True
            continue
        last_blank = False
        bar = "█" * int(round(p[order[0]] * 20))
        alts = "  ".join(f"{classes[j]} {p[j]:.2f}" for j in order[1:] if classes[j] != "<blank>")
        print(f"    {_fmt_t(times[i])}  {classes[order[0]]:16s} {p[order[0]]:.2f} {bar:20s} | {alts}")


def _load_entries(cfg: Config, videos: list[str]):
    """Sentence entries; videos already in the feature cache are not re-encoded."""
    from .features import build_sentence_cache, encode_sentence, load_sentence_cache, nfc
    cache = load_sentence_cache(cfg)
    if not videos:
        cache = cache or build_sentence_cache(cfg, _encoder(cfg))
        return list(cache["entries"].values())
    cached = cache["entries"] if cache else {}
    entries, enc = [], None
    for v in videos:
        name = nfc(Path(v).name)
        if name in cached:
            entries.append(cached[name])
        else:
            enc = enc or _encoder(cfg)
            entries.append(encode_sentence(cfg, enc, Path(v)))
    return entries


def cmd_transcribe(cfg: Config, args):
    from .evaluation import compare, load_glosses, summarize
    from .features import nfc
    from .pipeline import Recognizer

    if not cfg.segmenter_path.exists():
        sys.exit("segmenter not found; run `python -m lesco train` first")
    rec = Recognizer(cfg)
    glosses = load_glosses(cfg.glosses_file)
    entries = _load_entries(cfg, args.video)

    rows_all, rows_conf, report = [], [], []
    for e in entries:
        segs, probs = rec.transcribe(e, top_k=args.top_k, verify=not args.no_verify)
        hyp_all = [s.final_label for s in segs]
        hyp_conf = _dedup([s.final_label for s in segs if s.status == "confirmed"])
        _rule(f"{e['name']}")
        if e.get("text"):
            print(f"  Spanish sentence : {e['text']}")
        if args.timeline:
            _print_timeline(probs, e["times"], rec.classes, top_k=args.top_k, smooth=cfg.smooth_steps)
            print()
        print(f"  {'#':>2}  {'start':>8}  {'end':>8}  {'LSTM':14s} {'conf':>4}  {'prototype':14s} {'p':>4}  "
              f"{'DTW':14s} {'p':>4}  -> {'final':14s} {'p':>4}  {'status':9s}  alternatives")
        for i, s in enumerate(segs, 1):
            alts = ", ".join(f"{l} {p:.2f}" for l, p in (s.candidates or [])[1:])
            note = f"  [{s.note}]" if s.note else ""
            print(f"  {i:>2}  {_fmt_t(s.start):>8}  {_fmt_t(s.end):>8}  {s.label:14s} {s.lstm_conf:4.2f}  "
                  f"{(s.proto_label or '-'):14s} {(s.proto_score or 0):4.2f}  "
                  f"{(s.dtw_label or '-'):14s} {(s.dtw_score or 0):4.2f}  -> {s.final_label:14s} "
                  f"{s.final_conf:4.2f}  {s.status:9s}  {alts}{note}")
        print(f"  Predicted glosses: {_gloss_text(segs)}")
        ref = glosses.get(nfc(e["name"]))
        if ref:
            r = ref["glosses"]
            ca, cc = compare(r, hyp_all), compare(r, hyp_conf)
            ver = ref.get("verified", False)
            rows_all.append({**ca, "ref": r, "hyp": hyp_all, "verified": ver})
            rows_conf.append({**cc, "ref": r, "hyp": hyp_conf, "verified": ver})
            tag = "" if ver else "  [reference not verified]"
            print(f"  Reference glosses: {' '.join(r).upper()}{tag}")
            print(f"  confirmed only      : errors {cc['errors']}/{cc['ref_len']}  "
                  f"precision {cc['precision']:.2f}  recall {cc['recall']:.2f}")
            print(f"  confirmed+uncertain : errors {ca['errors']}/{ca['ref_len']}  "
                  f"precision {ca['precision']:.2f}  recall {ca['recall']:.2f}")
        report.append({"video": e["name"], "text": e.get("text"),
                       "segments": [asdict(s) for s in segs],
                       "glosses_confirmed": hyp_conf, "glosses_all": hyp_all,
                       "text_output": _gloss_text(segs),
                       "reference": ref["glosses"] if ref else None})

    if rows_all:
        _rule(f"Summary  (discard < {cfg.min_confidence:.2f} <= uncertain < {cfg.confirm_threshold:.2f} <= confirmed)")
        for subset in ["all references", "verified only"]:
            for name, rows in [("confirmed only", rows_conf), ("confirmed+uncertain", rows_all)]:
                sub = rows if subset == "all references" else [x for x in rows if x["verified"]]
                m = summarize(sub)
                if m:
                    print(f"  {subset:15s} {name:20s} n={m['sentences']:2d}  SER {m['SER']:.3f}  "
                          f"precision {m['precision']:.3f}  recall {m['recall']:.3f}  F1 {m['f1']:.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
        print(f"\nReport written to {args.json}")


def cmd_probe(cfg: Config, args):
    """Training-free test of the hypothesis: are the dictionary signs findable in sentences?"""
    from .evaluation import load_glosses
    from .features import nfc
    from .probe import probe_sentence, rank_metrics
    bank, norm = _bank_and_norm(cfg)
    bank_seqs = norm.bank_seqs(bank)
    entries = _load_entries(cfg, args.video)
    glosses = load_glosses(cfg.glosses_file)
    n_cls = len(set(bank["labels"]))
    rows, report = [], []
    for e in entries:
        ranking = probe_sentence(_sentence_feats(cfg, e, norm), e["times"], bank, bank_seqs)
        ref = glosses.get(nfc(e["name"]))
        _rule(e["name"])
        print("  top matches: " + ", ".join(
            f"{m.label}({m.cost:.3f}@{m.start:.1f}-{m.end:.1f}s)" for m in ranking[:args.top]))
        entry = {"video": e["name"], "ranking": [asdict(m) for m in ranking]}
        if ref:
            m = rank_metrics(ranking, ref["glosses"])
            m["verified"] = ref.get("verified", False)
            rows.append(m)
            entry["metrics"] = m
            tag = "" if m["verified"] else " [draft]"
            print(f"  reference{tag}: " + ", ".join(f"{g}=rank {m['ranks'].get(g, '-')}" for g in ref["glosses"]))
            print(f"  recall@|ref| {m['recall@k']:.2f}  recall@5 {m['recall@5']:.2f}  "
                  f"recall@10 {m['recall@10']:.2f}  MRR {m['mrr']:.2f}")
        report.append(entry)
    if rows:
        _rule(f"Probe summary (random baseline: mean rank {(n_cls + 1) / 2:.1f} of {n_cls}, "
              f"recall@5 ~ {5 / n_cls:.3f})")
        for name, sub in [("all references", rows), ("verified only", [r for r in rows if r["verified"]])]:
            if sub:
                avg = lambda k: float(np.nanmean([r[k] for r in sub]))
                print(f"  {name:15s} n={len(sub):2d}  mean rank {avg('mean_rank'):5.1f}  MRR {avg('mrr'):.3f}  "
                      f"recall@|ref| {avg('recall@k'):.3f}  recall@5 {avg('recall@5'):.3f}  "
                      f"recall@10 {avg('recall@10'):.3f}")
    if args.json:
        Path(args.json).write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float),
                                   encoding="utf-8")
        print(f"\nReport written to {args.json}")


def cmd_evaluate(cfg: Config, args):
    """Full evaluation: isolated signs, training-free probe and transcription, with a report."""
    from collections import Counter
    from .classifier import leave_one_out
    from .evaluation import compare, load_glosses, summarize
    from .features import nfc
    from .probe import probe_sentence, rank_metrics

    bank, norm = _bank_and_norm(cfg)
    labels = bank["labels"]
    n_cls = len(set(labels))
    glosses = load_glosses(cfg.glosses_file)
    entries = [e for e in _load_entries(cfg, []) if nfc(e["name"]) in glosses]
    out = {"n_sentences": len(entries), "n_verified": sum(glosses[nfc(e["name"])].get("verified", False)
                                                          for e in entries)}

    # 1. isolated signs ---------------------------------------------------------
    _rule("1. Isolated signs: leave-one-video-out")
    loo = leave_one_out(norm.bank_clip(bank), labels, center=False)
    print(f"  {loo['n']} videos, {n_cls} classes   top-1 {loo['top1']:.3f}   top-3 {loo['top3']:.3f}   "
          f"(chance {1 / n_cls:.3f})")
    out["isolated"] = {"top1": loo["top1"], "top3": loo["top3"], "per_class": loo["per_class"]}
    print(f"  {'mean vector (V-JEPA clip, prototype)':44s} top-1 {loo['top1']:.3f}   top-3 {loo['top3']:.3f}")
    from .pipeline import FeatureSet
    from .temporal import crossval_temporal
    fs = FeatureSet(cfg, bank, norm)
    tc = crossval_temporal(fs.bank_seqs, bank["seq_active"], labels, cfg)
    tag = "V-JEPA + hands" if cfg.use_hands else "V-JEPA"
    print(f"  {'temporal classifier (' + tag + ', sequence)':44s} top-1 {tc['top1']:.3f}   top-3 {tc['top3']:.3f}")
    out["isolated_temporal"] = {"top1": tc["top1"], "top3": tc["top3"], "per_class": tc["per_class"]}

    # 2. probe ------------------------------------------------------------------
    _rule("2. Training-free probe: subsequence DTW of every dictionary sign")
    bank_seqs = norm.bank_seqs(bank)
    prows = []
    for e in entries:
        ranking = probe_sentence(_sentence_feats(cfg, e, norm), e["times"], bank, bank_seqs)
        prows.append(rank_metrics(ranking, glosses[nfc(e["name"])]["glosses"]))
    avg = lambda k: float(np.nanmean([r[k] for r in prows]))
    out["probe"] = {k: avg(k) for k in ["mean_rank", "mrr", "recall@k", "recall@5", "recall@10"]}
    print(f"  mean rank {avg('mean_rank'):.1f} of {n_cls} (random {(n_cls + 1) / 2:.1f})   MRR {avg('mrr'):.3f}   "
          f"recall@|ref| {avg('recall@k'):.3f}   recall@5 {avg('recall@5'):.3f}   recall@10 {avg('recall@10'):.3f}")

    # 3. transcription ------------------------------------------------------------
    from .pipeline import Recognizer
    seg_path = Path(args.segmenter) if args.segmenter else cfg.segmenter_path
    rec = Recognizer(cfg, seg_path)
    w = rec.weights()
    fold_info = ""
    if rec.meta.get("folds"):
        fold_info = f", held-out-signer frame-acc {np.mean([f['val_acc'] for f in rec.meta['folds']]):.3f}"
    _rule(f"3. Transcription ({seg_path.name}: {rec.meta['n_members']} BiLSTM{fold_info})")
    print(f"  fusion weights LSTM {w[0]:.2f} / {cfg.verifier} {w[1]:.2f} / DTW {w[2]:.2f}"
          + (f"   (DTW tau {rec.dtw.tau} calibrated on dictionary, DTW isolated LOO acc "
             f"{rec.dtw.loo_acc:.3f})" if rec.dtw else "")
          + f"   duration prior {'on' if cfg.use_duration_prior else 'off'}")
    out["config"] = {"segmenter": str(seg_path), "members": rec.meta["n_members"], "weights": w,
                     "use_dtw": cfg.use_dtw, "duration_prior": cfg.use_duration_prior,
                     "confirm": cfg.confirm_threshold, "min_conf": cfg.min_confidence}
    per_sentence, tiers = [], {"confirmed": [], "confirmed+uncertain": []}
    n_conf = n_conf_ok = n_unc = n_unc_ok = 0
    ref_count, hit_count, fp_count = Counter(), Counter(), Counter()
    for e in entries:
        ref = glosses[nfc(e["name"])]
        r = ref["glosses"]
        segs, _ = rec.transcribe(e)
        conf = _dedup([s.final_label for s in segs if s.status == "confirmed"])
        allh = [s.final_label for s in segs]
        for s in segs:
            ok = s.final_label in r
            if s.status == "confirmed":
                n_conf += 1; n_conf_ok += ok
                if not ok:
                    fp_count[s.final_label] += 1
            else:
                n_unc += 1; n_unc_ok += ok
        for g in set(r):
            ref_count[g] += 1
            hit_count[g] += g in conf
        for name, hyp in [("confirmed", conf), ("confirmed+uncertain", allh)]:
            tiers[name].append({**compare(r, hyp), "ref": r, "hyp": hyp, "verified": ref.get("verified", False)})
        c = compare(r, conf)
        per_sentence.append({"video": e["name"], "text": e.get("text"), "reference": r,
                             "output": _gloss_text(segs), "confirmed": conf,
                             "errors": c["errors"], "precision": c["precision"], "recall": c["recall"],
                             "exact": conf == r, "verified": ref.get("verified", False)})

    print(f"  {'tier':22s} {'SER':>6} {'prec':>6} {'recall':>6} {'F1':>6} {'acc':>6}  exact sentences")
    out["transcription"] = {}
    for name, rows in tiers.items():
        m = summarize(rows)
        exact = sum(x["hyp"] == x["ref"] for x in rows)
        out["transcription"][name] = {**m, "exact": exact}
        print(f"  {name:22s} {m['SER']:6.3f} {m['precision']:6.3f} {m['recall']:6.3f} {m['f1']:6.3f} "
              f"{m['sign_acc']:6.3f}  {exact}/{len(rows)} = {m['sentence_acc']:.2f}")
    ver = [x for x in tiers["confirmed"] if x["verified"]]
    if ver:
        m = summarize(ver)
        print(f"  {'verified (confirmed)':22s} {m['SER']:6.3f} {m['precision']:6.3f} {m['recall']:6.3f} "
              f"{m['f1']:6.3f} {m['sign_acc']:6.3f}  {sum(x['hyp'] == x['ref'] for x in ver)}/{len(ver)}"
              f" = {m['sentence_acc']:.2f}")
    print("  acc = sign accuracy = 1 - SER;  exact = sentence accuracy")
    print(f"  segment accuracy: confirmed {n_conf_ok}/{n_conf} = {n_conf_ok / max(n_conf, 1):.3f}   "
          f"uncertain {n_unc_ok}/{n_unc} = {n_unc_ok / max(n_unc, 1):.3f}")
    out["segments"] = {"confirmed": [n_conf_ok, n_conf], "uncertain": [n_unc_ok, n_unc]}

    _rule("Per sentence (confirmed signs)")
    for p in per_sentence:
        mark = "✔" if p["exact"] else " "
        tag = "" if p["verified"] else "*"
        print(f"  {mark} {p['video'][:44]:44s}{tag:1s} REF {' '.join(p['reference']).upper():36s} "
              f"OUT {p['output']}")
    _rule("Per sign: detected (confirmed) / sentences containing it; false positives")
    rows = sorted(ref_count, key=lambda g: (-hit_count[g] / ref_count[g], g))
    for i in range(0, len(rows), 3):
        print("  " + "   ".join(f"{g:15s} {hit_count[g]}/{ref_count[g]}" for g in rows[i:i + 3]))
    if fp_count:
        print("  false positives: " + ", ".join(f"{g}×{n}" for g, n in fp_count.most_common()))
    out["per_sentence"] = per_sentence
    out["per_sign"] = {g: [hit_count[g], ref_count[g]] for g in rows}
    out["false_positives"] = dict(fp_count)
    print("\n  * reference not verified by a LESCO signer")
    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        print(f"\nReport written to {args.json}")


def cmd_annotate(cfg: Config, args):
    """Interactive verification of the reference glosses by a LESCO signer."""
    import platform
    import subprocess
    from .features import list_sign_videos, nfc

    path = cfg.glosses_file
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    known = {nfc(k): k for k in raw if not k.startswith("_")}
    classes = sorted({l for l, _ in list_sign_videos(cfg.signs_dir)})
    entries = _load_entries(cfg, [])
    rec = None
    if cfg.segmenter_path.exists():
        from .pipeline import Recognizer
        rec = Recognizer(cfg)

    def save():
        path.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    todo = [e for e in entries
            if args.all or not raw.get(known.get(nfc(e["name"]), ""), {}).get("verified", False)]
    print(f"{len(todo)} sentence(s) to verify. Dictionary signs:\n  " + ", ".join(classes))
    print("For each sentence type the signs IN THE ORDER THEY ARE SIGNED, separated by spaces.\n"
          "  [Enter] accept the draft   o = open video   s = skip   q = quit")
    for e in todo:
        key = known.get(nfc(e["name"]), e["name"])
        draft = raw.get(key, {}).get("glosses", [])
        _rule(e["name"])
        print(f"  Spanish sentence : {e.get('text')}")
        print(f"  Draft reference  : {' '.join(draft).upper() or '(none)'}")
        if rec is not None:
            segs, _ = rec.transcribe(e)
            print("  Model detected   : " + "  ".join(
                f"{s.final_label if s.status == 'confirmed' else s.final_label + '?'}"
                f"[{s.start:.1f}-{s.end:.1f}s]" for s in segs))
        while True:
            ans = input("  verified signs > ").strip().lower()
            if ans == "q":
                save()
                print(f"Saved {path}")
                return
            if ans == "s":
                break
            if ans == "o":
                opener = {"Darwin": ["open"], "Windows": ["cmd", "/c", "start", ""]}.get(platform.system(), ["xdg-open"])
                subprocess.run(opener + [e["path"]], check=False)
                continue
            tokens = draft if ans == "" else ans.replace(",", " ").split()
            unknown = [t for t in tokens if t not in classes]
            if unknown:
                print(f"  not in the dictionary: {', '.join(unknown)} (they can never be detected).")
                if input("  keep them anyway? [y/N] ").strip().lower() != "y":
                    continue
            raw[key] = {"glosses": tokens, "verified": True}
            save()
            print(f"  ✔ saved: {' '.join(tokens).upper()}")
            break
    save()
    print(f"\nSaved {path}")


def cmd_info(cfg: Config, args):
    from .features import list_sentence_videos, list_sign_videos
    signs = list_sign_videos(cfg.signs_dir)
    classes = sorted({l for l, _ in signs})
    _rule("Configuration")
    print(cfg.to_json())
    _rule("Data")
    print(f"  sign videos     : {len(signs)} in {len(classes)} classes")
    print(f"  classes         : {', '.join(classes)}")
    print(f"  sentence videos : {len(list_sentence_videos(cfg.sentences_dir))}")
    _rule("Artifacts")
    for p in [cfg.sign_bank_path, cfg.sentence_cache_path, cfg.segmenter_path]:
        print(f"  {'✔' if p.exists() else '✘'} {p}")


# ------------------------------------------------------------------- arg parsing
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="lesco", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", help="cuda | mps | cpu (default: auto)")
    p.add_argument("--fp16", action="store_true", help="half precision for the encoder")
    p.add_argument("--resolution", type=int, help="input resolution (default 384)")
    p.add_argument("--resize-mode", choices=["signer", "pad", "center", "squash"])
    p.add_argument("--sentence-norm", choices=["signer", "self"],
                   help="normalise sentences by nearest dictionary signer or by their own mean")
    p.add_argument("--fps", type=float, dest="target_fps", help="resampling rate (default 15)")
    p.add_argument("--chunk-frames", type=int, help="frames per encoder pass (default 16)")
    p.add_argument("--no-mod-embed", action="store_true", help="do not add V-JEPA 2.1 video modality embedding")
    p.add_argument("--no-rope-interleave", action="store_true", help="use V-JEPA 2 (non-interleaved) RoPE")
    p.add_argument("--artifacts", help="artifacts directory (default ./artifacts)")
    p.add_argument("--no-dtw", action="store_true", help="do not verify segments with DTW")
    p.add_argument("--no-duration-prior", action="store_true", help="do not demote too-short segments")
    p.add_argument("--dtw-agree", action="store_true",
                   help="high-precision mode: confirm a sign only if DTW agrees")
    p.add_argument("--hands", action="store_true",
                   help="add MediaPipe hand-shape features (default on)")
    p.add_argument("--verifier", choices=["temporal", "prototype"],
                   help="segment verifier: temporal sequence model (default) or mean-vector prototype")
    p.add_argument("--no-hands", action="store_true", help="V-JEPA features only (no MediaPipe)")
    p.add_argument("--no-visual", action="store_true", help="MediaPipe landmarks only (no V-JEPA features)")
    p.add_argument("--face-expr", action="store_true", help="add facial expression + head pose (MediaPipe face)")
    p.add_argument("--hand-weight", type=float, help="hand block norm relative to V-JEPA (default 1.0)")
    p.add_argument("--no-possessive-rule", dest="possessive_rule", action="store_false", default=True,
                   help="do not demote a MI that is not followed by a noun")
    p.add_argument("--no-agreement", dest="agreement", action="store_false", default=True,
                   help="do not confirm uncertain segments when the verifier and DTW agree")
    p.add_argument("--loc-jitter", type=float,
                   help="train: random per-sign shift of hand location, in shoulder widths (default 0)")
    p.add_argument("--seed", type=int, help="random seed for training (default 13)")
    p.add_argument("--face-zones", action="store_true",
                   help="add body-zone features: hand position relative to face, neck, chest")
    p.add_argument("--two-hand", action="store_true",
                   help="add two-hand features: contact/grip between the hands, relative position, pinch")
    p.add_argument("--closure", action="store_true",
                   help="add hand-closure dynamics: opening/closing over time, closing on contact")
    sub = p.add_subparsers(dest="command")

    sub.add_parser("info", help="show configuration, data and artifacts")
    sub.add_parser("embed-signs", help="encode LESCO-Signs into the sign bank")
    ev = sub.add_parser("eval-signs", help="leave-one-out accuracy on isolated signs")
    ev.add_argument("-v", "--verbose", action="store_true", help="list misclassified videos")
    sub.add_parser("embed-sentences", help="encode LESCO-Sentences (dense features cache)")

    an = sub.add_parser("annotate", help="verify the reference glosses of each sentence (LESCO signer)")
    an.add_argument("--all", action="store_true", help="also revisit already verified sentences")

    evs = sub.add_parser("evaluate", help="full evaluation of every sentence + report")
    evs.add_argument("--segmenter", help="segmenter checkpoint (default artifacts/segmenter.pt)")
    evs.add_argument("--json", default=None, help="write the report as JSON")

    pr = sub.add_parser("probe", help="training-free subsequence-DTW sign spotting (tests JEPA features)")
    pr.add_argument("video", nargs="*", help="video files (default: every sentence video)")
    pr.add_argument("--top", type=int, default=6, help="matches to print per sentence")
    pr.add_argument("--json", help="write a JSON report")

    c = sub.add_parser("classify", help="top-k signs for an isolated clip")
    c.add_argument("video")
    c.add_argument("--start", type=float)
    c.add_argument("--end", type=float)
    c.add_argument("--top-k", type=int, default=5)

    t = sub.add_parser("train", help="train the BiLSTM segmenter on synthetic sentences")
    t.add_argument("--epochs", type=int)
    t.add_argument("--ensemble", action="store_true",
                   help="train one model per held-out signer and average them (higher precision)")
    t.add_argument("--no-holdout", dest="holdout", action="store_false",
                   help="single model: use all 3 examples per class for training")
    t.add_argument("-v", "--verbose", action="store_true", help="print every epoch")

    r = sub.add_parser("transcribe", help="detect and label signs in sentence videos")
    r.add_argument("video", nargs="*", help="video files (default: every cached sentence)")
    r.add_argument("--no-verify", action="store_true", help="LSTM labels only, no prototype fusion")
    r.add_argument("--top-k", type=int, default=3, help="candidate classes shown per segment")
    r.add_argument("--timeline", action="store_true", help="show the top classes over time")
    r.add_argument("--min-conf", type=float, help="LSTM conf below this is discarded (default 0.4)")
    r.add_argument("--confirm", type=float, help="LSTM conf at/above this is confirmed (default 0.6)")
    r.add_argument("--min-steps", type=int)
    r.add_argument("--json", help="write a JSON report")
    return p


def apply_overrides(cfg: Config, a) -> Config:
    for attr in ["device", "resolution", "resize_mode", "target_fps", "chunk_frames", "sentence_norm"]:
        v = getattr(a, attr, None)
        if v is not None:
            setattr(cfg, attr, v)
    if a.fp16:
        cfg.fp16 = True
    if a.no_mod_embed:
        cfg.use_mod_embed = False
    if a.no_rope_interleave:
        cfg.rope_interleave = False
    if a.no_dtw:
        cfg.use_dtw = False
    if a.no_duration_prior:
        cfg.use_duration_prior = False
    if a.dtw_agree:
        cfg.dtw_must_agree = True
    if a.hands:
        cfg.use_hands = True
    if a.no_hands:
        cfg.use_hands = False
    if getattr(a, "no_visual", False):
        cfg.use_visual = False
    if getattr(a, "face_expr", False):
        cfg.face_expr = True
    if a.verifier:
        cfg.verifier = a.verifier
    if a.hand_weight is not None:
        cfg.hand_weight = a.hand_weight
    if not getattr(a, "possessive_rule", True):
        cfg.possessive_rule = False
    if not getattr(a, "agreement", True):
        cfg.confirm_by_agreement = False
    if getattr(a, "loc_jitter", None) is not None:
        cfg.loc_jitter = a.loc_jitter
    if getattr(a, "seed", None) is not None:
        cfg.seed = a.seed
    if getattr(a, "face_zones", False):
        cfg.face_zones = True
    if getattr(a, "two_hand", False):
        cfg.two_hand = True
    if getattr(a, "closure", False):
        cfg.closure = True
    if a.artifacts:
        cfg.artifacts_dir = Path(a.artifacts)
    if getattr(a, "epochs", None):
        cfg.epochs = a.epochs
    if getattr(a, "confirm", None) is not None:
        cfg.confirm_threshold = a.confirm
    if getattr(a, "min_conf", None) is not None:
        cfg.min_confidence = a.min_conf
    if getattr(a, "min_steps", None) is not None:
        cfg.min_segment_steps = a.min_steps
    return cfg


COMMANDS = {
    "info": cmd_info,
    "embed-signs": cmd_embed_signs,
    "eval-signs": cmd_eval_signs,
    "embed-sentences": cmd_embed_sentences,
    "classify": cmd_classify,
    "probe": cmd_probe,
    "train": cmd_train,
    "transcribe": cmd_transcribe,
    "evaluate": cmd_evaluate,
    "annotate": cmd_annotate,
}


def interactive(cfg: Config, parser: argparse.ArgumentParser):
    print(BANNER)
    menu = [
        ("Show configuration and data", ["info"]),
        ("Encode sign videos (build sign bank)", ["embed-signs"]),
        ("Evaluate isolated-sign recognition", ["eval-signs"]),
        ("Encode sentence videos", ["embed-sentences"]),
        ("Probe: spot dictionary signs in sentences (no training)", ["probe"]),
        ("Train BiLSTM segmenter", ["train"]),
        ("Transcribe all sentences + metrics", ["transcribe"]),
        ("Full evaluation report", ["evaluate", "--json", "artifacts/evaluation.json"]),
        ("Verify reference glosses (LESCO signer)", ["annotate"]),
        ("Transcribe one video file ...", None),
        ("Classify an isolated clip ...", None),
    ]
    while True:
        print()
        for i, (label, _) in enumerate(menu, 1):
            print(f"  [{i}] {label}")
        print("  [q] Quit")
        choice = input("\nSelect an option: ").strip().lower()
        if choice in {"q", "quit", "exit"}:
            return
        if not choice.isdigit() or not 1 <= int(choice) <= len(menu):
            continue
        label, argv = menu[int(choice) - 1]
        if argv is None:
            path = input("Video path: ").strip().strip("'\"")
            argv = ["transcribe", path] if label.startswith("Transcribe") else ["classify", path]
        try:
            a = parser.parse_args(argv)
            COMMANDS[a.command](apply_overrides(cfg, a), a)
        except (Exception, SystemExit) as exc:  # keep the menu alive
            print(f"\n[error] {exc}")


def main(argv: list[str] | None = None):
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = apply_overrides(Config(), args)
    if args.command is None:
        interactive(cfg, parser)
    else:
        COMMANDS[args.command](cfg, args)
