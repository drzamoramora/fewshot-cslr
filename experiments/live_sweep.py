"""Phrase-detector settings of the live app (tools/desktop_app.py): rest line x rest time.

MediaPipe runs once per sentence video (cached in artifacts/live_landmarks.pt); the phrase
detector is then replayed for every setting, and each phrase goes through the recogniser
(results cached per phrase span). Score: SER of the confirmed glosses of all phrases of a
video, concatenated, against the reference. Also reported: how many phrases per video.

Note: these are demo/UI settings, chosen on the 20 test sentences; they do not affect any
paper metric (the offline evaluation does not use the phrase detector).

Usage: .venv/bin/python experiments/live_sweep.py
"""
import importlib.util
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("lesco_app", ROOT / "tools" / "desktop_app.py")
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

from lesco.config import Config  # noqa: E402
from lesco.evaluation import compare, load_glosses, summarize  # noqa: E402
from lesco.features import list_sentence_videos, nfc  # noqa: E402
from lesco.hands import HandExtractor, _assign_sides  # noqa: E402

cfg = replace(Config(), fp16=True)
glosses = load_glosses(cfg.glosses_file)
cache_p = cfg.artifacts_dir / "live_landmarks.pt"


def read_stream(path):
    import cv2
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


def landmarks(stream):
    import mediapipe as mp
    with app.quiet_stderr():
        hand_lm, pose_lm = HandExtractor()._landmarkers()
    out = []
    with hand_lm, pose_lm:
        for n, (t, f) in enumerate(stream):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(f))
            ts = int(round(t * 1000)) + n
            pose = np.full((33, 4), np.nan, np.float32)
            hands = np.full((2, 21, 3), np.nan, np.float32)
            pr = pose_lm.detect_for_video(img, ts)
            if pr.pose_landmarks:
                pose[:] = [(p.x, p.y, p.z, p.visibility) for p in pr.pose_landmarks[0]]
            hr = hand_lm.detect_for_video(img, ts)
            found = [np.array([(p.x, p.y, p.z) for p in lm], np.float32) for lm in hr.hand_landmarks]
            for slot, lm in _assign_sides(found, pose):
                hands[slot] = lm
            out.append((hands, pose))
    return out


videos = list_sentence_videos(cfg.sentences_dir)
cache = torch.load(cache_p, weights_only=False) if cache_p.exists() else {}
streams = {}
for p in videos:
    name = nfc(p.name)
    streams[name] = read_stream(p)
    if name not in cache:
        cache[name] = landmarks(streams[name])
        torch.save(cache, cache_p)

rec = app.LiveRecognizer(cfg)


class Sink:
    def __init__(self):
        self.jobs = []

    def submit(self, job, final):
        if final:
            self.jobs.append(job)

    def idle(self):
        return True


memo = {}
results = {}
LINES = [2.0]
RESTS = [3.0]
for line, rest in itertools.product(LINES, RESTS):
    rows, n_phr, per = [], [], {}
    for p in videos:
        name = nfc(p.name)
        st = app.State("frase")
        st.rest_k = line
        sink = Sink()
        lw = app.LandmarkWorker(cfg, st, sink, rest, provisional=False)
        for (t, f), (h, po) in zip(streams[name], cache[name]):
            lw.on_frame(t, f, h, po)
        if lw.buf is not None:
            lw._close(streams[name][-1][0], forced=True)
        hyp = []
        for job in sink.jobs:
            key = (name, round(float(job["t0"]), 3), len(job["frames"]))
            if key not in memo:
                r = rec.run(job["frames"], job["times"], job["hands"], job["pose"], "frase")
                memo[key] = [s["label"] for s in r["segments"] if s["status"] == "confirmed"]
            hyp += memo[key]
        hyp = app.dedup(hyp)
        ref = glosses[name]["glosses"]
        rows.append({**compare(ref, hyp), "ref": ref, "hyp": hyp})
        n_phr.append(len(sink.jobs))
        per[name] = {"phrases": len(sink.jobs), "hyp": hyp}
    m = summarize(rows)
    results[f"line={line} rest={rest}"] = {"line": line, "rest": rest, **m, "phrases_mean": float(np.mean(n_phr)),
                                          "single_phrase": float(np.mean(np.array(n_phr) == 1)), "per_sentence": per}
    print(f"line {line:.1f}  rest {rest:.1f}   SER {m['SER']:.3f}  F1 {m['f1']:.3f}  exact {m['sentence_acc']:.2f}   "
          f"phrases/video {np.mean(n_phr):.2f}  one-phrase {np.mean(np.array(n_phr) == 1):.2f}", flush=True)
(cfg.artifacts_dir / "live_sweep_long.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
