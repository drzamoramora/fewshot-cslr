"""MediaPipe landmarks for the GSL continuous dataset (external test set).

GSL (Adaloglou et al., Zenodo 4756317) ships every sentence as a folder of JPG frames
(648x480, 30 fps): external/GSL/frames/<scenario>_signer<k>_rep<r>_sentences/sentencesNNNN/.
Each sentence is processed like a LESCO video in lesco/system/features.extract_video:
  * resampled to 15 fps (every second frame);
  * a square crop of the full frame height, centred on the dataset's signer box
    (bbox_for_gsl_continuous.txt), resized to 512 px (EXTRACT_SIZE);
  * MediaPipe hands + pose (same models, options and body-side assignment);
  * the per-frame motion mask (same threshold).

One .npz per recording folder (resumable): external/GSL/landmarks/<folder>.npz with, per
sentence key "sentencesNNNN": hands [T,2,21,3], pose [T,33,4], times [T], active [T].
--kind isolated does the same for the isolated clips (GSL_isolated.tar.gz from the dataset's
Google Drive, extracted to external/GSL/iso_extract/Greek_isolated/GSL_isol/
<scenario>_signer<k>_rep<r>_glosses/glossesNNNN/), with bbox_for_gsl_isolated.txt, into
external/GSL/landmarks_iso/<folder>.npz (keys "glossesNNNN/...").
Usage: .venv/bin/python experiments/gsl_extract.py [--kind sentences|isolated] [--workers 8] [--folders ...]
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GSL = ROOT / "external" / "GSL"
KIND = os.environ.get("GSL_KIND", "sentences")       # set from --kind before the worker pool starts
if KIND == "isolated":
    FRAMES, OUT = GSL / "iso_extract" / "Greek_isolated" / "GSL_isol", GSL / "landmarks_iso"
    BBOX = GSL / "meta" / "split" / "GSL_split" / "GSL_isolated" / "bbox_for_gsl_isolated.txt"
else:
    FRAMES, OUT = GSL / "frames", GSL / "landmarks"
    BBOX = GSL / "meta" / "split" / "GSL_split" / "GSL_continuous" / "bbox_for_gsl_continuous.txt"
SRC_FPS, STRIDE, SIZE = 30.0, 2, 512


def load_boxes() -> dict:
    boxes = {}
    for line in BBOX.read_text(encoding="utf-8").splitlines():
        if "|" not in line:
            continue
        k, v = line.split("|")
        d = dict(kv.strip().split(":") for kv in v.split(","))
        boxes[k.strip()] = tuple(int(d[x]) for x in ("x1", "x2", "y1", "y2"))
    return boxes


def read_sentence(folder: Path, box) -> tuple[np.ndarray, np.ndarray]:
    files = sorted(folder.glob("frame_*.jpg"))[::STRIDE]
    frames = []
    for f in files:
        img = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        cx = (box[0] + box[1]) / 2 if box else W / 2
        x0 = int(round(min(max(cx - H / 2, 0), max(W - H, 0))))
        sq = img[:, x0:x0 + H]
        if sq.shape[1] < H:                                     # frame narrower than tall: pad
            sq = cv2.copyMakeBorder(sq, 0, 0, 0, H - sq.shape[1], cv2.BORDER_CONSTANT)
        frames.append(cv2.resize(sq, (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    times = np.arange(len(frames)) * STRIDE / SRC_FPS
    return np.stack(frames) if frames else np.zeros((0, SIZE, SIZE, 3), np.uint8), times


def process_folder(name: str) -> str:
    import mediapipe as mp
    from lesco.config import Config
    from lesco.hands import HandExtractor, _assign_sides
    from lesco.video import active_mask, motion_energy
    out = OUT / f"{name}.npz"
    if out.exists():
        return f"skip {name}"
    cfg = Config()
    boxes = load_boxes()
    t0, data, n_frames = time.time(), {}, 0
    for sdir in sorted((FRAMES / name).iterdir()):
        if not sdir.is_dir():
            continue
        frames, times = read_sentence(sdir, boxes.get(f"{name}/{sdir.name}"))
        T = len(frames)
        hands = np.full((T, 2, 21, 3), np.nan, np.float32)
        pose = np.full((T, 33, 4), np.nan, np.float32)
        hand_lm, pose_lm = HandExtractor(SIZE)._landmarkers()
        with hand_lm, pose_lm:
            for t, frame in enumerate(frames):
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
                ts = int(round(times[t] * 1000)) + t
                pr = pose_lm.detect_for_video(img, ts)
                if pr.pose_landmarks:
                    pose[t] = [(p.x, p.y, p.z, p.visibility) for p in pr.pose_landmarks[0]]
                hr = hand_lm.detect_for_video(img, ts)
                found = [np.array([(p.x, p.y, p.z) for p in lm], np.float32) for lm in hr.hand_landmarks]
                for slot, lm in _assign_sides(found, pose[t]):
                    hands[t, slot] = lm
        active = active_mask(motion_energy(frames), cfg.motion_threshold, pad=2) if T else np.zeros(0, bool)
        k = sdir.name
        data.update({f"{k}/hands": hands.astype(np.float16), f"{k}/pose": pose.astype(np.float16),
                     f"{k}/times": times.astype(np.float32), f"{k}/active": np.asarray(active, bool)})
        n_frames += T
    tmp = OUT / f"{name}.tmp.npz"
    np.savez_compressed(tmp, **data)
    os.replace(tmp, out)
    return f"done {name}: {len(data) // 4} sentences, {n_frames} frames, {time.time() - t0:.0f}s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["sentences", "isolated"], default="sentences")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--folders", nargs="*")
    args = ap.parse_args()
    if args.kind != KIND:                             # workers re-import this module: pass the kind on
        os.environ["GSL_KIND"] = args.kind
        os.execv(sys.executable, [sys.executable, *sys.argv])
    OUT.mkdir(parents=True, exist_ok=True)
    names = args.folders or sorted(p.name for p in FRAMES.iterdir() if p.is_dir())
    # the signer-independent test signer first, so evaluation data is ready early
    names.sort(key=lambda n: (0 if "signer3" in n else 1, n))
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(process_folder, names), 1):
            print(f"[{i}/{len(names)} {time.time() - t0:.0f}s] {msg}", flush=True)
