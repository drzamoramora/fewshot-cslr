#!/usr/bin/env python
"""LESCO live: real-time sign-to-text demo and recorder for new examples.

The camera stays on. MediaPipe tracks the hands and the body live, and a phrase starts
when a hand rises above the *rest line* (drawn on screen). It ends when the hands have been
back at rest (below the line or out of the frame) for ``--rest`` seconds (3 s for
sentences, because signers drop their hands between signs; 1.2 s in one-sign mode). The
phrase, with 1.5 s of context on each side, then goes through the same recogniser as
``python -m lesco transcribe``: signer crop, V-JEPA 2.1 features, signer normalisation,
hand channel, BiLSTM segments, verifiers and rules. The recognised signs appear on screen.
While the person is still signing, the result is refreshed every ~1.5 s and as soon as the
hands drop (0.8 s); it becomes final after the rest time. Played back on the 20 sentence
videos, the live app matches the offline recogniser (experiments/live_check.py,
experiments/live_sweep.py).

Modes (key ``m``):
  frase  continuous signing -> sequence of glosses (BiLSTM segmenter + verifiers)
  seña   one sign per phrase -> top-3 of the temporal sign classifier

Recording new examples (key ``r`` = one sign, ``f`` = one sentence): type the label (or the
Spanish sentence), press Enter, wait for the 3-second countdown and sign. Recording stops
when the hands go back to rest, or with the same key. Videos are saved at the camera's
full resolution. By default they go to a staging folder:
    data/recordings/signs/<label>/<label>_<date-time>.mp4
    data/recordings/sentences/<category>_<sentence>.mp4
with one metadata line each in data/recordings/recordings.jsonl (signer, date, fps, size).
Review them before moving them into LESCO-Signs / LESCO-Sentences (the paper-1 dataset is
kept frozen). ``--save-to-dataset`` writes directly into LESCO-Signs / LESCO-Sentences
instead.

After adding examples to the dataset, run ``python -m lesco embed-signs`` and
``python -m lesco train`` so the recogniser learns them.

Calibration (key ``k``, recommended the first time someone signs): the app asks for 10
dictionary signs, one at a time, and uses them to learn that person's appearance (their own
mean V-JEPA feature, see LiveRecognizer.normalise). It is saved as
data/recordings/calibration/<signer>.npy and loaded next time with the same ``--signer``.

Key ``n`` switches the normalisation live (calibrated / dictionary average / nearest
dictionary signer) to compare them in a demo.

Keys: space start/stop a phrase by hand · m mode · k calibrate · n normalisation · r record a sign ·
      f record a sentence · c clear · + / - move the rest line · q / Esc quit

Usage:
  .venv/bin/python tools/desktop_app.py                       # webcam 0
  .venv/bin/python tools/desktop_app.py --camera 1 --signer ana   # loads/saves ana's calibration
  .venv/bin/python tools/desktop_app.py --source "LESCO-Sentences/cruz_estoy vomitando mucho.mp4"
  .venv/bin/python tools/desktop_app.py --source video.mp4 --headless   # no window, print results

The first run asks macOS for camera permission (for the terminal / VS Code).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import re
import sys
import threading
import time
import unicodedata
from collections import deque
from dataclasses import replace
from datetime import datetime
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lesco.config import Config  # noqa: E402

WORK_H = 540                 # working height of the frames (same as read_video "signer" mode)
PRE_ROLL = 1.5               # seconds of context kept before a phrase (like the dataset videos)
POST_ROLL = 1.5              # seconds of context kept after it
PROVISIONAL_EVERY = 1.5      # seconds between provisional results while signing
PAUSE_UPDATE = 0.8           # seconds at rest that trigger a full (still provisional) update
REST = {"frase": 3.0, "seña": 1.2}   # default seconds at rest that close a phrase, per mode
MAX_PHRASE = 20.0            # seconds; a longer phrase is closed automatically
REC_DIR = ROOT / "data" / "recordings"
NORM_LABELS = {"calib": "calibrada", "global": "sin calibrar", "cluster": "señante más parecido"}

HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
              (18, 19), (19, 20), (0, 17)]


# =========================================================================== recogniser
class LiveRecognizer:
    """Runs the offline pipeline on a phrase captured from the camera."""

    def __init__(self, cfg: Config):
        from lesco.encoder import JepaEncoder
        from lesco.pipeline import Recognizer
        self.cfg = cfg
        self.calib_feats = []
        self.rec = Recognizer(cfg)
        self.enc = JepaEncoder(cfg)
        dummy = np.zeros((16, cfg.resolution, cfg.resolution, 3), np.uint8)
        self.enc.sequence_features(dummy, np.arange(16) / cfg.target_fps)     # warm-up

    @staticmethod
    def _to_crop(hands, pose, box, W, H):
        """Landmarks normalised to the full frame -> normalised to the signer crop."""
        x0, y0, side = box
        h = hands.copy()
        h[..., 0] = (h[..., 0] * W - x0) / side
        h[..., 1] = (h[..., 1] * H - y0) / side
        h[..., 2] = h[..., 2] * W / side
        p = pose.copy()
        p[..., 0] = (p[..., 0] * W - x0) / side
        p[..., 1] = (p[..., 1] * H - y0) / side
        p[..., 2] = p[..., 2] * W / side
        return h, p

    # ---- signer normalisation ------------------------------------------------
    # The recogniser subtracts the signer's mean V-JEPA feature (appearance: person, clothes,
    # background, light). The dictionary signers have their own means. For someone new:
    #   "cluster"  nearest dictionary signer (the offline default; wrong if the guess is wrong),
    #   "global"   average of the dictionary signers,
    #   calibrated the person's own mean from ~10 signs (key k), saved per --signer.
    # On the 20 sentences, a wrong cluster raises SER from 0.183 to 0.325; the global mean
    # keeps 0.183 and a 10-sign calibration gives 0.192 (RESEARCH_LOG E18).
    norm_mode = "cluster"
    user_mean: np.ndarray | None = None
    calib_feats: list = []

    def raw_features(self, frames, times):
        from lesco.video import crop_square, signing_space_box
        box = signing_space_box(frames)
        crops = np.stack([crop_square(f, box, self.cfg.resolution) for f in frames])
        feats, st = self.enc.sequence_features(crops, times)
        return np.asarray(feats, np.float32), st, crops, box

    def normalise(self, feats, crops):
        if self.norm_mode == "calib" and self.user_mean is not None:
            return feats - self.user_mean
        if self.norm_mode == "global":
            return feats - self.rec.norm.seq_mean.mean(0)
        _, app = self.enc.clip_embedding(crops)
        return self.rec.norm.seq(feats, app, self.cfg.sentence_norm)

    def add_calibration(self, frames, times):
        feats, _, _, _ = self.raw_features(frames, times)
        self.calib_feats.append(feats)

    def finish_calibration(self, path: Path | None):
        self.user_mean = np.concatenate(self.calib_feats).mean(0).astype(np.float32)
        self.norm_mode = "calib"
        n = len(self.calib_feats)
        self.calib_feats = []
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, self.user_mean)
        return n

    def features(self, frames, times, hands, pose):
        from lesco.hands import step_features
        cfg, rec = self.cfg, self.rec
        feats, st, crops, box = self.raw_features(frames, times)
        X = self.normalise(feats, crops)
        hf = rec.features.hands
        if hf is not None:
            H, W = frames[0].shape[:2]
            h, p = self._to_crop(hands, pose, box, W, H)
            raw = {"hands": h, "pose": p, "times": times}
            steps = step_features(raw, len(X), self.enc.tubelet, face=hf.face, two=hf.two, close=hf.close)
            X = np.concatenate([X, hf._scale(steps)], 1)
        return X.astype(np.float32), st, crops

    def run(self, frames, times, hands, pose, mode: str) -> dict:
        t0 = time.time()
        X, st, crops = self.features(frames, times, hands, pose)
        out = {"mode": mode, "duration": float(times[-1] - times[0])}
        if mode == "frase":
            segs, _ = self.rec.transcribe_features(X, st)
            out["segments"] = [{"label": s.final_label, "conf": float(s.final_conf), "status": s.status,
                                "start": float(s.start), "end": float(s.end),
                                "candidates": [(l, float(p)) for l, p in (s.candidates or [])]} for s in segs]
        else:
            from lesco.features import step_mask_from_frames
            from lesco.temporal import _active_span
            from lesco.video import active_mask, motion_energy
            act = step_mask_from_frames(active_mask(motion_energy(crops), self.cfg.motion_threshold, pad=2),
                                        len(X), self.enc.tubelet)
            s, e = _active_span(act)
            if self.rec.temporal is not None:
                p = self.rec.temporal.probabilities(X[s:e])
            else:
                p = self.rec.clf.probabilities(X[s:e].mean(0)[None])[0]
            order = np.argsort(-p)[:3]
            out["top"] = [(self.rec.labels[j], float(p[j])) for j in order]
        out["seconds"] = time.time() - t0
        return out


class quiet_stderr:
    """Silences C-level stderr (MediaPipe / TFLite load messages) inside a with-block."""

    def __enter__(self):
        sys.stderr.flush()
        self.saved = os.dup(2)
        self.null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self.null, 2)

    def __exit__(self, *a):
        sys.stderr.flush()
        os.dup2(self.saved, 2)
        os.close(self.null)
        os.close(self.saved)


def dedup(seq: list[str]) -> list[str]:
    return [g for i, g in enumerate(seq) if i == 0 or g != seq[i - 1]]


def result_text(r: dict) -> str:
    if r["mode"] == "frase":
        return " ".join(s["label"].upper() if s["status"] == "confirmed" else f"({s['label']}?)"
                        for s in r["segments"]) or "(nada)"
    return " / ".join(f"{l.upper()} {p:.0%}" for l, p in r["top"])


# =========================================================================== shared state
class State:
    def __init__(self, mode: str):
        self.lock = threading.Lock()
        self.mode = mode
        self.status = "esperando"           # esperando | señando | procesando
        self.busy = False
        self.provisional: dict | None = None
        self.last: dict | None = None
        self.history: deque = deque(maxlen=6)
        self.landmarks = None               # (hands [2,21,3], pose [33,4]) of the latest frame
        self.rest_k = 2.0
        self.manual = False                 # phrase started with the space bar
        self.manual_stop = False
        self.message = ""
        self.message_until = 0.0
        self.phrase_events: list = []       # (time, "start"/"end") for the recorder
        self.calib: dict | None = None      # {"labels": [...], "i": n done} while calibrating
        self.norm_label = "sin calibrar"

    @property
    def calibrating(self) -> bool:
        return self.calib is not None

    def say(self, msg: str, secs: float = 4.0):
        with self.lock:
            self.message, self.message_until = msg, time.time() + secs


# =========================================================================== workers
class RecognitionWorker(threading.Thread):
    """Runs final phrases first; a provisional job only when nothing else is waiting."""

    def __init__(self, rec: LiveRecognizer, st: State, verbose: bool, calib_path: Path | None = None):
        super().__init__(daemon=True)
        self.rec, self.st, self.verbose, self.calib_path = rec, st, verbose, calib_path
        self.cv = threading.Condition()
        self.finals: deque = deque()
        self.provisional = None
        self.running = True

    def submit(self, job: dict, final: bool):
        with self.cv:
            if final:
                self.finals.append(job)
                self.provisional = None
            else:
                self.provisional = job
            self.cv.notify()

    def idle(self) -> bool:
        with self.cv:
            return not self.finals and self.provisional is None and not self.st.busy

    def run(self):
        while self.running:
            with self.cv:
                while self.running and not self.finals and self.provisional is None:
                    self.cv.wait(0.2)
                if not self.running:
                    return
                if self.finals:
                    job, final = self.finals.popleft(), True
                else:
                    job, final = self.provisional, False
                    self.provisional = None
                self.st.busy = True
            if job.get("calib"):
                self._calibration_step(job)
                continue
            try:
                r = self.rec.run(job["frames"], job["times"], job["hands"], job["pose"], job["mode"])
            except Exception as e:  # noqa: BLE001
                r = None
                self.st.say(f"error: {e}")
                print(f"[error] {e}", flush=True)
            with self.st.lock:
                self.st.busy = False
                if final and self.st.status == "procesando" and not self.finals:
                    self.st.status = "esperando"
                if r is not None:
                    if final:
                        r["clock"] = datetime.now().strftime("%H:%M:%S")
                        self.st.last = r
                        self.st.history.appendleft(r)
                        self.st.provisional = None
                    elif self.st.status == "señando":
                        self.st.provisional = r
            if r is not None and final and self.verbose:
                print(f"[{r['clock']}] {result_text(r):60s}  ({r['duration']:.1f} s de video, "
                      f"{r['seconds']:.1f} s de cálculo)", flush=True)

    def _calibration_step(self, job: dict):
        """One calibration sign: keep its raw V-JEPA features; after the last, set the mean."""
        try:
            self.rec.add_calibration(job["frames"], job["times"])
            ok = True
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"[error] calibración: {e}", flush=True)
        done = None
        with self.st.lock:
            self.st.busy = False
            if self.st.status == "procesando":
                self.st.status = "esperando"
            c = self.st.calib
            if c is not None and ok:
                c["i"] += 1
                if c["i"] >= len(c["labels"]):
                    done = True
        if ok and not done:
            self.st.say(f"✓ {job['calib'].upper()} registrada", 2)
        if done:
            n = self.rec.finish_calibration(self.calib_path)
            with self.st.lock:
                self.st.calib = None
                self.st.norm_label = "calibrada"
            self.st.say(f"Calibración lista ({n} señas). Ya puede señar.", 6)
            print(f"[calibración] lista con {n} señas" +
                  (f", guardada en {self.calib_path.relative_to(ROOT)}" if self.calib_path else ""), flush=True)


class LandmarkWorker(threading.Thread):
    """MediaPipe hands + pose on every 15-fps frame, and the phrase detector."""

    def __init__(self, cfg: Config, st: State, recw, rest: float | None, provisional: bool, keep_all: bool = False):
        super().__init__(daemon=True)
        self.all_landmarks: list | None = [] if keep_all else None     # for offline checks
        self.cfg, self.st, self.recw = cfg, st, recw
        self.rest_fixed, self.provisional_on = rest, provisional
        self.pause_sent = False
        self.q: queue.Queue = queue.Queue()
        self.pre: deque = deque(maxlen=max(1, int(PRE_ROLL * cfg.target_fps)))
        self.buf: list | None = None
        self.last_active = 0.0
        self.start_t = 0.0
        self.last_prov = 0.0
        self.active_run = 0
        self.done = threading.Event()

    def push(self, t: float, frame_rgb: np.ndarray):
        self.q.put((t, frame_rgb))

    def finish(self):
        self.q.put(None)

    @property
    def rest(self) -> float:
        if self.st.calibrating:
            return REST["seña"]
        return self.rest_fixed if self.rest_fixed is not None else REST[self.st.mode]

    def _active(self, hands, pose) -> bool:
        present = [h for h in hands if not np.isnan(h[0, 0])]
        if not present:
            return False
        if np.isnan(pose[11, 0]) or np.isnan(pose[12, 0]):
            return True
        sy = (pose[11, 1] + pose[12, 1]) / 2
        sw = abs(pose[11, 0] - pose[12, 0])
        line = sy + self.st.rest_k * sw
        return any(h[0, 1] < line for h in present)

    def _job(self, frames, final: bool) -> dict:
        job = {"frames": [f[1] for f in frames],
               "times": np.array([f[0] for f in frames], np.float32) - frames[0][0],
               "hands": np.stack([f[2] for f in frames]), "pose": np.stack([f[3] for f in frames]),
               "mode": self.st.mode, "final": final, "t0": frames[0][0]}
        c = self.st.calib
        if final and c is not None and c["i"] < len(c["labels"]):
            job["calib"] = c["labels"][c["i"]]
        return job

    def _close(self, t: float, forced: bool = False):
        buf = self.buf
        self.buf = None
        if not forced:                      # keep POST_ROLL of rest after the last active frame
            buf = [f for f in buf if f[0] <= self.last_active + POST_ROLL]
        with self.st.lock:
            self.st.status = "esperando"
            self.st.manual = False
            self.st.phrase_events.append((t, "end"))
        if len(buf) >= 8:
            with self.st.lock:
                self.st.status = "procesando"
            self.recw.submit(self._job(buf, True), final=True)

    def on_frame(self, t, frame, hands, pose):
        """Phrase detector: one 15-fps frame with its landmarks."""
        rec = (t, frame, hands, pose)
        if self.all_landmarks is not None:
            self.all_landmarks.append((hands, pose))
        with self.st.lock:
            self.st.landmarks = (hands, pose)
            manual, manual_stop = self.st.manual, self.st.manual_stop
            self.st.manual_stop = False
        active = self._active(hands, pose)
        self.active_run = self.active_run + 1 if active else 0
        if self.buf is None:
            if manual or self.active_run >= 2:
                self.buf = list(self.pre)
                self.start_t = self.last_prov = t
                self.last_active = t
                with self.st.lock:
                    self.st.status = "señando"
                    self.st.phrase_events.append((t, "start"))
            self.pre.append(rec)
        if self.buf is not None:
            self.buf.append(rec)
            prov_on = self.provisional_on and not self.st.calibrating
            if active or manual:
                self.last_active = t
                self.pause_sent = False
            if manual_stop:
                self._close(t, forced=True)
            elif not manual and t - self.last_active >= self.rest:
                self._close(t)
            elif t - self.start_t >= MAX_PHRASE:
                self._close(t, forced=True)
            elif prov_on and not self.pause_sent and t - self.last_active >= PAUSE_UPDATE:
                self.pause_sent = True               # hands just dropped: refresh now
                self.last_prov = t
                self.recw.submit(self._job(self.buf, False), final=False)
            elif (prov_on and t - self.last_prov >= PROVISIONAL_EVERY
                  and t - self.start_t >= 1.0 and self.recw.idle()):
                self.last_prov = t
                self.recw.submit(self._job(self.buf, False), final=False)

    def run(self):
        from lesco.hands import HandExtractor, _assign_sides
        import mediapipe as mp
        with quiet_stderr():                       # MediaPipe prints C++ warnings on load
            hand_lm, pose_lm = HandExtractor()._landmarkers()
        n = 0
        with hand_lm, pose_lm:
            while True:
                item = self.q.get()
                if item is None:
                    break
                t, frame = item
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
                ts = int(round(t * 1000)) + n
                n += 1
                pose = np.full((33, 4), np.nan, np.float32)
                hands = np.full((2, 21, 3), np.nan, np.float32)
                pr = pose_lm.detect_for_video(img, ts)
                if pr.pose_landmarks:
                    pose[:] = [(p.x, p.y, p.z, p.visibility) for p in pr.pose_landmarks[0]]
                hr = hand_lm.detect_for_video(img, ts)
                found = [np.array([(p.x, p.y, p.z) for p in lm], np.float32) for lm in hr.hand_landmarks]
                for slot, lm in _assign_sides(found, pose):
                    hands[slot] = lm
                self.on_frame(t, frame, hands, pose)
            if self.buf is not None:
                self._close(time.time(), forced=True)
        self.done.set()


# =========================================================================== recorder
def slug(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", s)


class Recorder:
    def __init__(self, args, st: State, classes: list[str]):
        self.args, self.st, self.classes = args, st, classes
        self.kind = None            # "sign" | "sentence"
        self.typing: str | None = None
        self.text = ""
        self.countdown_end = 0.0
        self.writer = None
        self.path: Path | None = None
        self.t_start = 0.0
        self.frames = 0
        self.size = (0, 0)
        self.fps = 30.0
        self.saw_start = False

    @property
    def recording(self) -> bool:
        return self.writer is not None

    def begin_typing(self, kind: str):
        if self.recording or self.typing is not None:
            return
        self.kind, self.typing = kind, ""

    def key(self, k: int) -> bool:
        """Handles a key while typing; True if consumed."""
        if self.typing is None:
            return False
        if k in (13, 10):
            if self.typing.strip():
                self.text = self.typing.strip()
                self.typing = None
                self.countdown_end = time.time() + 3.0
            return True
        if k == 27:
            self.typing = None
            return True
        if k in (8, 127):
            self.typing = self.typing[:-1]
            return True
        if 32 <= k < 256:
            self.typing += chr(k) if k < 128 else bytes([k]).decode("latin-1")
        return True

    def _target(self) -> Path:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        if self.kind == "sign":
            label = slug(self.text)
            if self.args.save_to_dataset:
                d = ROOT / "LESCO-Signs" / label
                d.mkdir(parents=True, exist_ok=True)
                i = 1
                while (d / f"{label}_{i}.mp4").exists():
                    i += 1
                return d / f"{label}_{i}.mp4"
            d = REC_DIR / "signs" / label
            d.mkdir(parents=True, exist_ok=True)
            return d / f"{label}_{stamp}.mp4"
        name = f"{self.args.category}_{re.sub(r'[/:]', ' ', self.text)}"
        d = (ROOT / "LESCO-Sentences") if self.args.save_to_dataset else (REC_DIR / "sentences")
        d.mkdir(parents=True, exist_ok=True)
        p = d / f"{name}.mp4"
        return p if not p.exists() else d / f"{name} ({stamp}).mp4"

    def tick(self, frame_bgr: np.ndarray, fps: float, t_wall: float):
        """Called for every camera frame."""
        if self.countdown_end and t_wall >= self.countdown_end:
            self.countdown_end = 0.0
            self.path = self._target()
            h, w = frame_bgr.shape[:2]
            self.size, self.fps = (w, h), fps
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            self.t_start, self.frames, self.saw_start = t_wall, 0, False
            with self.st.lock:
                self.st.phrase_events.clear()
        if self.writer is not None:
            self.writer.write(frame_bgr)
            self.frames += 1
            with self.st.lock:
                ev = list(self.st.phrase_events)
                self.st.phrase_events.clear()
            for _, e in ev:
                if e == "start":
                    self.saw_start = True
                elif e == "end" and self.saw_start:
                    self.stop()
                    return
            if t_wall - self.t_start > 30:
                self.stop()

    def stop(self):
        if self.writer is None:
            return
        self.writer.release()
        self.writer = None
        dur = self.frames / max(self.fps, 1e-3)
        meta = {"file": str(self.path.relative_to(ROOT)), "kind": self.kind,
                ("label" if self.kind == "sign" else "text"): slug(self.text) if self.kind == "sign" else self.text,
                "signer": self.args.signer, "recorded": datetime.now().isoformat(timespec="seconds"),
                "fps": round(self.fps, 2), "width": self.size[0], "height": self.size[1],
                "frames": self.frames, "duration_s": round(dur, 2),
                "in_dataset": bool(self.args.save_to_dataset)}
        REC_DIR.mkdir(parents=True, exist_ok=True)
        with open(REC_DIR / "recordings.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        new = self.kind == "sign" and slug(self.text) not in self.classes
        self.st.say(f"Guardado: {self.path.name} ({dur:.1f} s)" + ("  · clase nueva" if new else ""), 6)
        print(f"[grabación] {meta['file']}  {dur:.1f} s", flush=True)


# =========================================================================== drawing
class Painter:
    PANEL_W = 470

    def __init__(self):
        from PIL import ImageFont
        sup = Path("/System/Library/Fonts/Supplemental")

        def font(name, size):
            for p in (sup / name, sup / "Arial.ttf", Path("/System/Library/Fonts/Helvetica.ttc")):
                try:
                    return ImageFont.truetype(str(p), size)
                except OSError:
                    continue
            return ImageFont.load_default()
        self.f_big = font("Arial Bold.ttf", 34)
        self.f_mid = font("Arial Bold.ttf", 22)
        self.f_txt = font("Arial.ttf", 18)
        self.f_small = font("Arial.ttf", 14)

    @staticmethod
    def overlay(img: np.ndarray, st: State, mirror: bool):
        """Hand skeletons and the rest line on the (already mirrored) camera image."""
        h, w = img.shape[:2]
        with st.lock:
            lm, k = st.landmarks, st.rest_k
        if lm is None:
            return
        hands, pose = lm
        fx = (lambda x: 1 - x) if mirror else (lambda x: x)
        if not np.isnan(pose[11, 0]) and not np.isnan(pose[12, 0]):
            sy = (pose[11, 1] + pose[12, 1]) / 2
            sw = abs(pose[11, 0] - pose[12, 0])
            y = int((sy + k * sw) * h)
            for x in range(0, w, 24):
                cv2.line(img, (x, y), (min(w, x + 12), y), (190, 190, 190), 1, cv2.LINE_AA)
            cv2.putText(img, "reposo", (8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (190, 190, 190), 1, cv2.LINE_AA)
        for s, col in ((0, (80, 200, 255)), (1, (255, 170, 80))):
            L = hands[s]
            if np.isnan(L[0, 0]):
                continue
            pts = [(int(fx(p[0]) * w), int(p[1] * h)) for p in L]
            for a, b in HAND_EDGES:
                cv2.line(img, pts[a], pts[b], col, 2, cv2.LINE_AA)
            for p in pts:
                cv2.circle(img, p, 3, (255, 255, 255), -1, cv2.LINE_AA)

    def panel(self, st: State, rec: Recorder, height: int, fps: float) -> np.ndarray:
        from PIL import Image, ImageDraw
        W = self.PANEL_W
        im = Image.new("RGB", (W, height), (24, 26, 30))
        d = ImageDraw.Draw(im)
        with st.lock:
            status, mode, busy = st.status, st.mode, st.busy
            prov, last, hist = st.provisional, st.last, list(st.history)
            msg = st.message if time.time() < st.message_until else ""
        y = 14
        # status badge
        if rec.recording:
            badge, col = "● GRABANDO", (230, 60, 60)
        elif rec.countdown_end:
            badge, col = f"Grabando en {max(0, rec.countdown_end - time.time()):.0f}…", (230, 140, 60)
        elif status == "señando":
            badge, col = "SEÑANDO", (70, 190, 110)
        elif busy or status == "procesando":
            badge, col = "PROCESANDO", (225, 175, 60)
        else:
            badge, col = "ESPERANDO", (130, 135, 145)
        bw = d.textlength(badge, font=self.f_mid) + 24
        d.rounded_rectangle((14, y, 14 + bw, y + 36), 8, fill=col)
        d.text((26, y + 6), badge, font=self.f_mid, fill=(255, 255, 255))
        d.text((W - 150, y + 9), f"modo: {mode}", font=self.f_txt, fill=(200, 200, 205))
        y += 54

        def wrap_tokens(tokens, font, x0, y, maxw, gap=10, lh=42):
            x = x0
            for text, colr in tokens:
                tw = d.textlength(text, font=font)
                if x + tw > maxw and x > x0:
                    x, y = x0, y + lh
                d.text((x, y), text, font=font, fill=colr)
                x += tw + gap
            return y + lh

        with st.lock:
            calib = dict(st.calib) if st.calib else None
            norm_label = st.norm_label
            lm = st.landmarks
        d.text((W - 150, y - 22), norm_label[:24], font=self.f_small, fill=(140, 140, 150))
        if lm is not None and (np.isnan(lm[1][11, 0]) or np.isnan(lm[1][12, 0])):
            d.text((16, y - 14), "Aléjese: no se ven los hombros", font=self.f_small,
                   fill=(240, 160, 100))
        if calib is not None:                       # calibration prompt replaces the result
            i, labs = calib["i"], calib["labels"]
            d.rounded_rectangle((10, y, W - 10, y + 150), 10, fill=(40, 60, 90))
            d.text((24, y + 12), f"Calibración {min(i + 1, len(labs))}/{len(labs)}", font=self.f_mid,
                   fill=(220, 230, 255))
            d.text((24, y + 46), "Haga la seña:", font=self.f_txt, fill=(200, 210, 230))
            d.text((24, y + 72), labs[min(i, len(labs) - 1)].upper(), font=self.f_big, fill=(255, 255, 255))
            d.text((24, y + 118), "y baje las manos. (k = cancelar)", font=self.f_small, fill=(180, 190, 210))
            y += 170
            prov, last = None, None
        live = prov is not None and status == "señando"
        if live:
            last = {**prov, "clock": "en curso"}
        d.text((16, y), "En curso…" if live else "Resultado", font=self.f_small, fill=(150, 150, 160))
        y += 20
        if calib is not None:
            pass
        elif last is None:
            d.text((16, y), "Haga una seña frente a la cámara", font=self.f_txt, fill=(170, 170, 175))
            y += 30
            if norm_label == "sin calibrar":
                d.text((16, y), "Primera vez: presione k para calibrar (10 señas)", font=self.f_small,
                       fill=(240, 200, 120))
            y += 24
        elif last["mode"] == "frase":
            toks = [(s["label"].upper(), (255, 255, 255)) if s["status"] == "confirmed"
                    else (f"{s['label']}?", (150, 150, 160)) for s in last["segments"]] or [("(nada)", (150, 150, 160))]
            y = wrap_tokens(toks, self.f_big, 16, y, W - 16)
        else:
            y = wrap_tokens([(last["top"][0][0].upper(), (255, 255, 255))], self.f_big, 16, y, W - 16)
        # details of the last result: per-sign confidence or top-3
        if last is not None:
            rows = ([(s["label"], s["conf"], s["status"] == "confirmed") for s in last["segments"]]
                    if last["mode"] == "frase" else [(l, p, i == 0) for i, (l, p) in enumerate(last["top"])])
            for lab, p, strong in rows[:6]:
                d.text((16, y), lab, font=self.f_txt, fill=(230, 230, 235) if strong else (150, 150, 160))
                x0, x1 = 200, W - 70
                d.rounded_rectangle((x0, y + 5, x1, y + 17), 4, fill=(45, 48, 55))
                d.rounded_rectangle((x0, y + 5, x0 + max(4, int((x1 - x0) * p)), y + 17), 4,
                                    fill=(90, 160, 230) if strong else (95, 100, 110))
                d.text((x1 + 8, y), f"{p:.0%}", font=self.f_txt, fill=(200, 200, 205))
                y += 26
            d.text((16, y), f"{last['clock']} · {last['duration']:.1f} s de video · {last['seconds']:.1f} s de cálculo",
                   font=self.f_small, fill=(130, 130, 140))
            y += 26
        # history
        y = max(y + 8, height - 240)
        d.text((16, y), "Historial", font=self.f_small, fill=(150, 150, 160))
        y += 20
        for r in hist[1:6]:
            d.text((16, y), f"{r['clock']}  {result_text(r)}"[:58], font=self.f_small, fill=(175, 175, 182))
            y += 20
        # typing prompt / message / help
        if rec.typing is not None:
            q = "Etiqueta de la seña" if rec.kind == "sign" else "Frase en español"
            d.rounded_rectangle((10, height - 118, W - 10, height - 62), 8, fill=(50, 54, 62))
            d.text((20, height - 114), f"{q} (Enter = grabar, Esc = cancelar):", font=self.f_small, fill=(200, 200, 205))
            d.text((20, height - 94), rec.typing + "▏", font=self.f_mid, fill=(255, 255, 255))
        elif msg:
            d.text((16, height - 100), msg[:60], font=self.f_small, fill=(240, 200, 120))
        d.text((16, height - 50), "espacio frase · m modo · k calibrar · r/f grabar seña/frase",
               font=self.f_small, fill=(120, 125, 135))
        d.text((16, height - 30), f"c limpiar · n normalización · +/- reposo · q salir   {fps:4.1f} fps",
               font=self.f_small, fill=(120, 125, 135))
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


# =========================================================================== main
def open_capture(args):
    """Video file, or the camera. On macOS the first run triggers the permission prompt and
    the camera only opens once it is granted, so keep retrying for a while."""
    if args.source is not None:
        cap = cv2.VideoCapture(args.source)
        if not cap.isOpened():
            sys.exit(f"No se pudo abrir el video {args.source}")
        return cap
    deadline = time.time() + 30
    while True:
        cap = cv2.VideoCapture(args.camera, cv2.CAP_AVFOUNDATION) if sys.platform == "darwin" \
            else cv2.VideoCapture(args.camera)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            return cap
        cap.release()
        if time.time() > deadline:
            sys.exit("No se pudo abrir la cámara. En macOS, dé permiso de cámara a la aplicación desde la que "
                     "corre esto (Terminal, iTerm o VS Code) en Configuración del Sistema > Privacidad y "
                     "seguridad > Cámara, cierre esa aplicación y vuelva a abrirla. Otra cámara: --camera 1.")
        print("Esperando permiso de cámara…", flush=True)
        time.sleep(2)


def main():
    ap = argparse.ArgumentParser(description="LESCO live sign-to-text demo and recorder")
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--source", help="video file instead of the camera (played in real time)")
    ap.add_argument("--loop", action="store_true", help="repeat --source")
    ap.add_argument("--headless", action="store_true", help="no window; print the results (with --source)")
    ap.add_argument("--mode", choices=["frase", "seña", "sena"], default="frase")
    ap.add_argument("--rest", type=float, help="seconds at rest that close a phrase (default 3 frase, 1.2 seña)")
    ap.add_argument("--rest-line", type=float, default=2.0,
                    help="rest line, in shoulder widths below the shoulders (adjust with +/-)")
    ap.add_argument("--no-provisional", action="store_true", help="only final results")
    ap.add_argument("--signer", default="unknown", help="signer id stored with each recording")
    ap.add_argument("--category", default="demo", help="prefix of recorded sentence files")
    ap.add_argument("--save-to-dataset", action="store_true",
                    help="write recordings straight into LESCO-Signs / LESCO-Sentences")
    ap.add_argument("--artifacts", help="artifacts folder (default: artifacts/)")
    ap.add_argument("--face-zones", action="store_true")
    ap.add_argument("--two-hand", action="store_true")
    ap.add_argument("--closure", action="store_true")
    ap.add_argument("--fp32", action="store_true", help="V-JEPA in float32 (slower; fp16 is default)")
    ap.add_argument("--no-mirror", action="store_true", help="do not mirror the camera preview")
    ap.add_argument("--norm", choices=["auto", "cluster", "global"], default="auto",
                    help="signer normalisation without calibration: nearest dictionary signer (cluster) "
                         "or their average (global); auto = global for the camera, cluster for --source")
    ap.add_argument("--calib-signs", type=int, default=10, help="signs asked in the calibration (key k)")
    args = ap.parse_args()
    mode = "seña" if args.mode in ("seña", "sena") else "frase"

    cfg = Config()
    cfg = replace(cfg, fp16=not args.fp32, face_zones=args.face_zones, two_hand=args.two_hand,
                  closure=args.closure, **({"artifacts_dir": Path(args.artifacts)} if args.artifacts else {}))
    from_file = args.source is not None
    cap = open_capture(args)                     # first, so macOS asks for the camera right away
    print("Cargando modelos (V-JEPA 2.1, segmentador, verificadores)…", flush=True)
    rec = LiveRecognizer(cfg)
    rec.norm_mode = args.norm if args.norm != "auto" else ("cluster" if from_file else "global")
    st = State(mode)
    st.rest_k = args.rest_line
    calib_path = REC_DIR / "calibration" / f"{slug(args.signer) or 'unknown'}.npy"
    if calib_path.exists() and not from_file and args.signer != "unknown":
        rec.user_mean = np.load(calib_path).astype(np.float32)
        rec.norm_mode = "calib"
        st.norm_label = f"calibrada ({calib_path.stem})"
        print(f"Calibración cargada: {calib_path.relative_to(ROOT)}", flush=True)
    st.norm_label = NORM_LABELS[rec.norm_mode] + (f" ({calib_path.stem})" if rec.norm_mode == "calib" else "")
    recw = RecognitionWorker(rec, st, verbose=True, calib_path=calib_path)
    recw.start()
    lmw = LandmarkWorker(cfg, st, recw, args.rest, provisional=not (args.no_provisional or args.headless))
    lmw.start()

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not src_fps or src_fps > 120:
        src_fps = 30.0
    recorder = Recorder(args, st, rec.rec.labels)
    painter = None if args.headless else Painter()
    mirror = not args.no_mirror and not from_file
    step = 1.0 / cfg.target_fps
    next_t, idx, t0 = 0.0, 0, time.time()
    fps_ema, last_wall = src_fps, time.time()
    file_offset = 0.0
    win = "LESCO en vivo"
    print("Listo. " + ("Procesando video…" if args.headless else "Ventana abierta (q para salir)."), flush=True)

    while True:
        ok, bgr = cap.read()
        if not ok:
            if from_file and args.loop:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                file_offset += idx / src_fps + 1.0
                idx = 0
                continue
            break
        now = time.time()
        if from_file:
            t = file_offset + idx / src_fps
            if not args.headless:                       # play in real time
                lag = (t0 + t) - now
                if lag > 0:
                    time.sleep(lag)
        else:
            t = now - t0
        idx += 1
        dt = now - last_wall
        last_wall = now
        if dt > 0:
            fps_ema = 0.9 * fps_ema + 0.1 / dt

        if t + 1e-6 >= next_t:                          # 15-fps stream for the recogniser
            next_t += step
            if next_t < t:
                next_t = t + step
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            if h > WORK_H:
                rgb = cv2.resize(rgb, (round(w * WORK_H / h), WORK_H), interpolation=cv2.INTER_AREA)
            lmw.push(t, rgb)

        recorder.tick(bgr, fps_ema if not from_file else src_fps, now)
        if args.headless:
            continue

        h, w = bgr.shape[:2]
        disp = cv2.resize(bgr, (round(w * WORK_H / h), WORK_H), interpolation=cv2.INTER_AREA)
        if mirror:
            disp = cv2.flip(disp, 1)
        painter.overlay(disp, st, mirror)
        if recorder.recording:
            cv2.rectangle(disp, (2, 2), (disp.shape[1] - 3, disp.shape[0] - 3), (60, 60, 230), 4)
        frame = np.hstack([disp, painter.panel(st, recorder, disp.shape[0], fps_ema)])
        cv2.imshow(win, frame)
        k = cv2.waitKey(1)
        if k < 0:
            continue
        k &= 0xFF
        if recorder.key(k):
            continue
        if k in (ord("q"), 27):
            break
        if k == ord(" "):
            with st.lock:
                if lmw.buf is None:
                    st.manual = True
                else:
                    st.manual_stop = True
        elif k == ord("m"):
            with st.lock:
                st.mode = "seña" if st.mode == "frase" else "frase"
            st.say(f"Modo: {st.mode}")
        elif k == ord("c"):
            with st.lock:
                st.last, st.provisional = None, None
                st.history.clear()
        elif k in (ord("+"), ord("=")):
            with st.lock:
                st.rest_k = round(st.rest_k + 0.1, 2)
        elif k in (ord("-"), ord("_")):
            with st.lock:
                st.rest_k = round(max(0.2, st.rest_k - 0.1), 2)
        elif k == ord("n"):                              # compare normalisations live
            order = (["calib"] if rec.user_mean is not None else []) + ["global", "cluster"]
            rec.norm_mode = order[(order.index(rec.norm_mode) + 1) % len(order)] \
                if rec.norm_mode in order else order[0]
            with st.lock:
                st.norm_label = NORM_LABELS[rec.norm_mode]
            st.say(f"Normalización: {NORM_LABELS[rec.norm_mode]}")
        elif k == ord("k"):
            with st.lock:
                if st.calib is not None:
                    st.calib = None
                    msg = "Calibración cancelada"
                else:
                    rng = np.random.default_rng()
                    labs = [l for l in rec.rec.labels]
                    pick = [labs[j] for j in rng.choice(len(labs), min(args.calib_signs, len(labs)), replace=False)]
                    st.calib = {"labels": pick, "i": 0}
                    rec.calib_feats = []
                    msg = "Calibración: haga cada seña que aparece y baje las manos"
            st.say(msg)
        elif k == ord("r"):
            if recorder.recording and recorder.kind == "sign":
                recorder.stop()
            else:
                recorder.begin_typing("sign")
        elif k == ord("f"):
            if recorder.recording and recorder.kind == "sentence":
                recorder.stop()
            else:
                recorder.begin_typing("sentence")

    recorder.stop()
    cap.release()
    lmw.finish()
    lmw.done.wait(30)
    while not recw.idle():                              # let the last phrase finish
        time.sleep(0.1)
    recw.running = False
    if not args.headless:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
