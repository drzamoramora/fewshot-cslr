"""Gloss boundaries inside the GSL continuous sentences, recovered from the isolated release (E27).

The isolated archive (GSL_isolated.tar.gz, dataset Google Drive) has, per scenario
(AST = police, KEP = kep, YGEIA = health; 1-5), extracted_timestamps<SC><n>.csv
(start_ms, end_ms, mid_ms, cumulative frame start/end/mid) row-aligned with
extracted_annotations_<SC><n>.csv (<recording>_glosses/glossesNNNN | gloss). Within a
recording the isolated clips come in the order of the sentences, so the clips of sentence j are
the next len(glosses_j) clips, and the sentence folder starts at the first clip's start:
    frame offset of a gloss = round((start_ms - sentence_start_ms) * 30 / 1000).
Checks (E27): 498 of 525 recordings have exactly as many clips as sentence glosses; in those,
9,741 of 9,795 sentences have a frame count within 2 of the timestamp span, and the first
frame of 52 of 60 random clips matches the sentence frame at the predicted offset (the rest at +-1).
Sentences that fail either check, or where more than half of the isolated labels differ from
the sentence's glosses (ignoring "?" and spaces; most differences are naming variants such as
ΒΟΗΘΩ / ΒΟΗΘΕΙΑ), are left out.

Output: external/GSL/gloss_boundaries.json
  {"<recording>_sentences/sentencesNNNN": {"glosses": [...], "frames": [[start, end], ...]}}
  frames at 30 fps, end exclusive, labels from the continuous split (the sentence's own glosses).
Usage: python experiments/gsl_boundaries.py
"""
import collections
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
G = ROOT / "external" / "GSL"
ISO = G / "iso_extract" / "Greek_isolated" / "GSL_isol"
SCEN = {"AST": "police", "KEP": "kep", "YGEIA": "health"}
FPS = 30.0

clips = collections.defaultdict(list)           # recording -> [(start_ms, end_ms, clip gloss)]
for f in sorted(ISO.glob("extracted_timestamps*.csv")):
    m = re.match(r"extracted_timestamps([A-Z]+)(\d)\.csv", f.name)
    ts = [l.split(",") for l in f.read_text().splitlines() if l.strip()]
    an = [l.split("|") for l in (ISO / f"extracted_annotations_{m.group(1)}{m.group(2)}.csv")
          .read_text(encoding="utf-8").splitlines() if l.strip()]
    for t, a in zip(ts, an):
        rec = a[0].strip().split("/")[0].replace("_glosses", "_sentences")
        clips[rec].append((float(t[0]), float(t[1]), a[1].strip()))

sents = collections.defaultdict(list)
for sp in ("train", "dev", "test"):
    for line in (G / "meta/split/GSL_split/GSL_continuous" / f"gsl_split_SI_{sp}.csv").read_text(
            encoding="utf-8").splitlines():
        p, g = line.split("|")
        rec, s = p.split("/")[-2:]
        sents[rec].append((s, g.split()))

out, skipped_rec, skipped_sent, label_diff, n_gloss = {}, [], 0, 0, 0
for rec, ss in sorted(sents.items()):
    ss.sort()
    cl = clips.get(rec, [])
    if sum(len(g) for _, g in ss) != len(cl):
        skipped_rec.append(rec)
        continue
    i = 0
    for s, g in ss:
        part = cl[i:i + len(g)]
        i += len(g)
        n_frames = len(os.listdir(G / "frames" / rec / s))
        t0 = part[0][0]
        span = round((part[-1][1] - t0) * FPS / 1000) + 1
        if abs(n_frames - span) > 2:
            skipped_sent += 1
            continue
        norm = lambda x: x.replace(";", "").replace(" ", "")
        if sum(norm(c[2]) != norm(x) for c, x in zip(part, g)) > len(g) / 2:   # likely misaligned
            skipped_sent += 1
            continue
        fr = [[round((a - t0) * FPS / 1000), min(n_frames, round((b - t0) * FPS / 1000) + 1)] for a, b, _ in part]
        label_diff += sum(c[2] != x for c, x in zip(part, g))
        n_gloss += len(g)
        out[f"{rec}/{s}"] = {"glosses": g, "frames": fr}

(G / "gloss_boundaries.json").write_text(json.dumps(out, ensure_ascii=False))
print(f"{len(out)} sentences with boundaries; skipped {len(skipped_rec)} recordings (clip count "
      f"mismatch) and {skipped_sent} sentences (frame span or label mismatch); {label_diff}/{n_gloss} glosses "
      f"labelled differently in the isolated annotations")
