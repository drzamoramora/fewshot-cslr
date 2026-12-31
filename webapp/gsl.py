"""Greek Sign Language (GSL) in the web demo (video files).

The model is a GSL run of the frozen method (artifacts/gsl/<run>/, trained on the
signer-independent training split by experiments/gsl_run.py), decoded with the same frozen
rule as the paper's test (experiments/gsl_final_test.py).

GSL ships every sentence as a folder of JPG frames, so the demo:
  * takes its sample sentences from the SI *dev* split (signer 3, never seen in training).
    The SI test split is never shown, so the demo cannot be used to look at test results;
  * reads the sentence landmarks already extracted by experiments/gsl_extract.py
    (external/GSL/landmarks/), the same input the paper's evaluation used;
  * turns frames into small H.264 videos for the browser, cached in artifacts/previews/gsl/:
    whole sentences for playback, and each dictionary example cut at its re-aligned
    boundaries (cuts.json of the run).
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from lesco.evaluation import compare
from lesco.pipeline import dedup
from lesco.system.features import step_active
from lesco.system.recognizer import SignRecognizer

ROOT = Path(__file__).resolve().parents[1]
GSL = ROOT / "external" / "GSL"
FRAMES = GSL / "frames"
LANDMARKS = GSL / "landmarks"
SPLIT = GSL / "meta" / "split" / "GSL_split" / "GSL_continuous"
DEFAULT_RUN = ROOT / "artifacts" / "gsl" / "e28_k10_f1_r1"     # frozen method, 10 examples per gloss, seed 13
CACHE = ROOT / "artifacts" / "previews" / "gsl"
SRC_FPS, STEP_FRAMES = 30.0, 2                                 # GSL frames at 30 fps; one step = 2 frames
SAMPLES = 30
PREVIEW_HEIGHT = 360
ALPHA_MC, ALPHA_CT, BETA_MS, BLANK = 15.2, 22.8, 0.3, 0.2       # frozen decode rule (paper, Section IV)


def available(run_dir: Path = DEFAULT_RUN) -> bool:
    return (run_dir / "run.json").exists() and FRAMES.is_dir() and LANDMARKS.is_dir() and SPLIT.is_dir()


def _boxes() -> dict:
    out = {}
    f = SPLIT / "bbox_for_gsl_continuous.txt"
    if not f.exists():
        return out
    for line in f.read_text(encoding="utf-8").splitlines():
        if "|" in line:
            k, v = line.split("|")
            d = dict(kv.strip().split(":") for kv in v.split(","))
            out[k.strip()] = (int(d["x1"]), int(d["x2"]))
    return out


def frozen_recognizer(run_dir: Path) -> SignRecognizer:
    """A GSL run with the paper's frozen decode rule (thresholds scaled by the vocabulary size)."""
    rec = SignRecognizer(run_dir)
    K = len(rec.labels)
    med = float(np.median([max(1, int(a.sum())) for a in rec.bank["actives"]]))
    rec.cfg = replace(rec.cfg, min_confidence=ALPHA_MC / K, confirm_threshold=ALPHA_CT / K,
                      min_segment_steps=max(1, int(round(BETA_MS * med))), blank_scale=BLANK)
    return rec


class UploadOnly:
    """GSL for a deployed demo (webapp --assets): the model for uploaded videos only; samples
    and dictionary videos come from the exported assets (tools/build_space.py)."""

    def __init__(self, run_dir: Path):
        self.rec = frozen_recognizer(run_dir)


class GSLDemo:
    def __init__(self, run_dir: Path = DEFAULT_RUN):
        self.rec = frozen_recognizer(run_dir)
        self.cuts = json.loads((run_dir / "cuts.json").read_text(encoding="utf-8"))
        self.boxes = _boxes()
        self.lock = threading.Lock()
        self.samples = self._pick_samples()
        final = ROOT / "artifacts" / "gsl_final" / "test.json"
        self.test_wer = None
        if final.exists():
            for v in json.loads(final.read_text(encoding="utf-8")).values():
                if v.get("run") == run_dir.name:
                    self.test_wer = v["WER"]

    # ------------------------------------------------------------ samples
    def _pick_samples(self) -> dict[str, list[str]]:
        """Sample sentences of signer 3 (SI dev, never seen in training): key -> glosses.

        A fixed random draw (seed 0) of SAMPLES distinct sentences (first repetition, at
        least 3 glosses, each gloss sequence once), so the samples are representative of
        the dev split, neither the easiest nor repeats of one sentence; no selection by
        result."""
        seen, pool = set(), []
        for line in (SPLIT / "gsl_split_SI_dev.csv").read_text(encoding="utf-8").splitlines():
            path, glosses = line.split("|")
            folder, sent = path.split("/")[-2:]
            g = glosses.split()
            if "_rep1_" not in folder or len(g) < 3 or tuple(g) in seen:
                continue
            if not (FRAMES / folder / sent).is_dir():
                continue
            seen.add(tuple(g))
            pool.append((f"{folder}/{sent}", g))
        idx = sorted(np.random.RandomState(0).choice(len(pool), min(SAMPLES, len(pool)), replace=False))
        return {pool[i][0]: pool[i][1] for i in idx}

    def sample_list(self) -> list[dict]:
        return [{"name": k, "title": f"{k.split('_')[0]} · {k.split('/')[-1][-4:]} · {' '.join(g)}"}
                for k, g in self.samples.items()]

    # ------------------------------------------------------------- videos
    def _write(self, frames: list[Path], out: Path, crop_x: tuple | None = None) -> Path:
        with self.lock:
            if out.exists():
                return out
            out.parent.mkdir(parents=True, exist_ok=True)
            first = cv2.imread(str(frames[0]))
            H, W = first.shape[:2]
            x0, x1 = crop_x if crop_x else (0, W)
            w = x1 - x0
            size = (int(round(w * PREVIEW_HEIGHT / H / 2)) * 2, PREVIEW_HEIGHT)
            tmp = out.with_suffix(".tmp.mp4")
            writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"avc1"), SRC_FPS, size)
            if not writer.isOpened():
                raise RuntimeError("no H.264 encoder available in OpenCV")
            for f in frames:
                img = cv2.imread(str(f))
                writer.write(cv2.resize(img[:, x0:x1], size, interpolation=cv2.INTER_AREA))
            writer.release()
            tmp.replace(out)
            return out

    def sentence_video(self, key: str) -> Path:
        folder, sent = key.split("/")
        return self._write(sorted((FRAMES / folder / sent).glob("frame_*.jpg")),
                           CACHE / f"{folder}__{sent}.mp4")

    def _crop_x(self, key: str, W: int, H: int) -> tuple[int, int]:
        """Square of the full frame height centred on the signer, as in gsl_extract.py."""
        box = self.boxes.get(key)
        cx = (box[0] + box[1]) / 2 if box else W / 2
        x0 = int(round(min(max(cx - H / 2, 0), max(W - H, 0))))
        return x0, min(W, x0 + H)

    def example_video(self, index: int) -> Path:
        key = self.rec.bank["keys"][index]                 # "<folder>/<sentence>#<gloss position>"
        sent_key, j = key.split("#")
        folder, sent = sent_key.split("/")
        files = sorted((FRAMES / folder / sent).glob("frame_*.jpg"))
        c = self.cuts.get(sent_key)
        if c and int(j) + 1 < len(c):
            s, e = c[int(j)] * STEP_FRAMES, c[int(j) + 1] * STEP_FRAMES
            files = files[s:max(e, s + 1)]
        img = cv2.imread(str(files[0]))
        return self._write(files, CACHE / f"ex_{self.rec.run_dir.name}_{index}.mp4",
                           self._crop_x(sent_key, img.shape[1], img.shape[0]))

    # ------------------------------------------------------------ analyze
    def analyze_sample(self, key: str, top_k: int = 3) -> dict:
        t0 = time.time()
        folder, sent = key.split("/")
        z = np.load(LANDMARKS / f"{folder}.npz")
        lm = {k: z[f"{sent}/{k}"] for k in ("hands", "pose", "times", "active")}
        lm["hands"], lm["pose"] = lm["hands"].astype(np.float32), lm["pose"].astype(np.float32)
        r = self.rec
        feats, times = r.features(lm)
        segments = r.transcribe_steps(feats, times, top_k)
        confirmed = dedup([s["label"] for s in segments if s["status"] == "confirmed"])
        n_frames = len(list((FRAMES / folder / sent).glob("frame_*.jpg")))
        ref = self.samples[key]
        return {"duration": n_frames / SRC_FPS, "segments": segments, "glosses": confirmed,
                "text": " ".join(s["label"] if s["status"] == "confirmed" else f"({s['label']}?)"
                                 for s in segments) or "(none)",
                "as_one_sign": r.search(feats, top_k, step_active(lm["active"])),
                "landmarks": self._display(key, lm), "reference": ref, "comparison": compare(ref, confirmed),
                "seconds": round(time.time() - t0, 2)}

    def _display(self, key: str, lm: dict) -> dict:
        """Hand landmarks of the square crop -> fractions of the full frame (overlay)."""
        folder, sent = key.split("/")
        first = next(iter(sorted((FRAMES / folder / sent).glob("frame_*.jpg"))), None)
        if first is None:
            return {"times": [], "hands": []}
        H, W = cv2.imread(str(first)).shape[:2]
        x0, _ = self._crop_x(key, W, H)
        xy = lm["hands"][..., :2].copy()
        xy[..., 0] = (xy[..., 0] * H + x0) / W
        out = [[None if np.isnan(h[0, 0]) else np.round(h, 4).tolist() for h in f] for f in xy]
        return {"times": np.round(lm["times"], 3).tolist(), "hands": out}

    def summary(self) -> dict:
        s = self.rec.summary()
        s["test_wer"] = self.test_wer
        return s
