"""Checks that the live app (tools/desktop_app.py) reproduces the offline recogniser.

For each of the 20 sentence videos, played as if it were the camera:
  A. offline       - the stored evaluation (python -m lesco evaluate), for reference;
  B. live, whole   - live feature path (MediaPipe on the full frame, fp16 V-JEPA) on the
                     whole video, no phrase detection: isolates the feature differences;
  C. live, phrases - the full live app: rest-line phrase detection, then B per phrase,
                     glosses of all phrases concatenated.
Reports SER on confirmed signs for each, and the per-sentence outputs.

Usage: .venv/bin/python experiments/live_check.py [--rest-line 1.3] [--rest 0.8]
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("lesco_app", ROOT / "tools" / "desktop_app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

from dataclasses import replace  # noqa: E402

from lesco.config import Config  # noqa: E402
from lesco.evaluation import compare, load_glosses, summarize  # noqa: E402
from lesco.features import list_sentence_videos, nfc  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rest-line", type=float, default=2.0)
ap.add_argument("--rest", type=float, default=None)
ap.add_argument("--out", default="live_check.json")
args = ap.parse_args()

cfg = replace(Config(), fp16=True)
rec = app.LiveRecognizer(cfg)
glosses = load_glosses(cfg.glosses_file)
ev = {s["video"]: s for s in json.loads((cfg.artifacts_dir / "evaluation.json").read_text())["per_sentence"]}


def read_stream(path):
    """15-fps working frames, as the app feeds them to MediaPipe."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out, next_t, i = [], 0.0, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        if t + 1e-6 >= next_t:
            next_t += 1 / cfg.target_fps
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if h > app.WORK_H:
                rgb = cv2.resize(rgb, (round(w * app.WORK_H / h), app.WORK_H), interpolation=cv2.INTER_AREA)
            out.append((t, rgb))
    return out


class Sink:
    """Stands in for the recognition worker: collects the final phrases."""

    def __init__(self):
        self.jobs = []

    def submit(self, job, final):
        if final:
            self.jobs.append(job)

    def idle(self):
        return True


def confirmed(r):
    return [s["label"] for s in r["segments"] if s["status"] == "confirmed"]


rows = {"offline": [], "live_whole": [], "live_phrases": []}
report = []
for path in list_sentence_videos(cfg.sentences_dir):
    name = nfc(path.name)
    ref = glosses[name]["glosses"]
    st = app.State("frase")
    st.rest_k = args.rest_line
    sink = Sink()
    lmw = app.LandmarkWorker(cfg, st, sink, args.rest, provisional=False, keep_all=True)
    lmw.start()
    stream = read_stream(path)
    for t, f in stream:
        lmw.push(t, f)
    lmw.finish()
    lmw.done.wait()
    # B: whole video, landmarks from the live worker (concatenate all frames it saw)
    frames = [f for _, f in stream]
    times = np.array([t for t, _ in stream], np.float32)
    whole = lmw.all_landmarks
    rb = rec.run(frames, times - times[0], np.stack([h for h, _ in whole]), np.stack([p for _, p in whole]), "frase")
    hb = app.dedup(confirmed(rb))
    # C: phrases
    hc, parts = [], []
    for job in sink.jobs:
        r = rec.run(job["frames"], job["times"], job["hands"], job["pose"], "frase")
        hc += confirmed(r)
        parts.append(f"[{job['times'][-1]:.1f}s] {app.result_text(r)}")
    hc = app.dedup(hc)
    ha = ev[name]["confirmed"]
    for k, h in (("offline", ha), ("live_whole", hb), ("live_phrases", hc)):
        rows[k].append({**compare(ref, h), "ref": ref, "hyp": h})
    report.append({"video": name, "ref": ref, "offline": ha, "live_whole": hb, "live_phrases": hc, "phrases": parts})
    print(f"{name[:44]:44s} ref {' '.join(ref).upper():32s} | off {' '.join(ha).upper():32s} | "
          f"whole {' '.join(hb).upper():32s} | phrases {' || '.join(parts)}", flush=True)

summary = {k: summarize(v) for k, v in rows.items()}
for k, m in summary.items():
    print(f"{k:13s} SER {m['SER']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}  "
          f"exact {m['sentence_acc']:.2f}")
(cfg.artifacts_dir / args.out).write_text(json.dumps({"args": vars(args), "summary": summary, "per_sentence": report},
                                                     indent=1, ensure_ascii=False))
