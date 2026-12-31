"""How fast the signers sign, and whether speed explains the GSL errors (E31; no test data).

GSL: annotated gloss boundaries inside the sentences (external/GSL/gloss_boundaries.json, E27)
of the SI training split give, per sentence, the duration of each sign, the pause between
consecutive signs, and the signing rate (signs per second from the first sign's start to
the last sign's end). LESCO has no boundaries inside sentences, so its rate is the number of
reference signs over the active span of each sentence (motion mask of the recogniser); its dictionary clips
give the duration of a sign signed alone.
Error vs speed: per-sentence WER of the frozen method on SI dev (artifacts/gsl_final/dev.json,
runs k3 s13 and k10 s13), grouped into thirds by signing rate (dev signer 3, rate from the
annotated boundaries).
Output: artifacts/signing_speed.json
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.evaluation import compare, load_glosses  # noqa: E402
from lesco.features import list_sentence_videos, nfc  # noqa: E402
from lesco.system.features import build_bank, extract_video, system_config  # noqa: E402

FPS = 30.0
GSL = ROOT / "external" / "GSL"
SPLITS = GSL / "meta" / "split" / "GSL_split" / "GSL_continuous"
bounds = json.loads((GSL / "gloss_boundaries.json").read_text(encoding="utf-8"))


def split_keys(name):
    return [("/".join(l.split("|")[0].split("/")[-2:])) for l in
            (SPLITS / f"gsl_split_SI_{name}.csv").read_text(encoding="utf-8").splitlines()]


def rate(fr):
    span = (fr[-1][1] - fr[0][0]) / FPS
    return len(fr) / span if span > 0 else np.nan


out = {}
# ---- GSL training split
durs, gaps, rates = [], [], []
for k in split_keys("train"):
    b = bounds.get(k)
    if not b or len(b["frames"]) < 2:
        continue
    fr = b["frames"]
    durs += [(e - s) / FPS for s, e in fr]
    gaps += [(fr[i + 1][0] - fr[i][1]) / FPS for i in range(len(fr) - 1)]
    rates.append(rate(fr))
durs, gaps, rates = map(np.asarray, (durs, gaps, rates))
out["gsl_train"] = {"sentences": len(rates), "signs_per_s_median": float(np.nanmedian(rates)),
                    "sign_duration_median_s": float(np.median(durs)), "gap_median_s": float(np.median(gaps)),
                    "gap_le_0.13s_frac": float(np.mean(gaps <= 0.134)),     # at most one step (2 frames at 15 fps)
                    "gap_le_0.27s_frac": float(np.mean(gaps <= 0.267))}

# ---- LESCO
cfg = system_config()
gl = load_glosses(cfg.glosses_file)
lr = []
for p in list_sentence_videos(cfg.sentences_dir):
    ref = gl.get(nfc(p.name))
    if not ref:
        continue
    lm = extract_video(p, cfg)                     # same motion mask as the recogniser
    t, a = np.asarray(lm["times"]), np.asarray(lm["active"], bool)
    if a.any():
        idx = np.where(a)[0]
        lr.append(len(ref["glosses"]) / max(1e-6, t[idx[-1]] - t[idx[0]]))
bank = build_bank(cfg, log=lambda *_: None)
step = 2.0 / cfg.target_fps
ldur = [max(1, int(np.asarray(a).sum())) * step for a in bank["actives"]]
out["lesco"] = {"sentences": len(lr), "signs_per_s_median": float(np.median(lr)),
                "dictionary_sign_duration_median_s": float(np.median(ldur))}

# ---- GSL dev: error vs signing rate (frozen method)
dev = json.loads((ROOT / "artifacts" / "gsl_final" / "dev.json").read_text(encoding="utf-8"))
for run in ("k3_s13", "k10_s13"):
    rows = []
    for s in dev[run]["per_sentence"]:
        b = bounds.get(s["key"])
        if not b or len(b["frames"]) < 2 or len(b["frames"]) != len(s["ref"]):
            continue
        c = compare(s["ref"], s["hyp"])
        rows.append((rate(b["frames"]), c["errors"], c["ref_len"]))
    rows.sort()
    thirds = np.array_split(np.arange(len(rows)), 3)
    res = []
    for name, ix in zip(("slowest third", "middle third", "fastest third"), thirds):
        e = sum(rows[i][1] for i in ix)
        m = sum(rows[i][2] for i in ix)
        res.append({"group": name, "sentences": len(ix), "signs_per_s_median": float(np.median([rows[i][0] for i in ix])),
                    "WER": e / m})
    out[f"gsl_dev_{run}_by_rate"] = {"sentences": len(rows), "groups": res}

(ROOT / "artifacts" / "signing_speed.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
