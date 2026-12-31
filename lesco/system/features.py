"""Landmark-only feature pipeline: MediaPipe hands + pose, no video encoder.

This is the deployed system of the paper. E19 (RESEARCH_LOG.md) showed that landmark
features with body zones and two-hand relations match V-JEPA 2.1 + landmarks on the
sentences and on isolated signs, while running ~50x faster without a GPU.

Time grid: frames are resampled to ``cfg.target_fps`` (15 fps) and averaged in steps of
two frames (0.13 s), the same grid the V-JEPA experiments used, so every model and
decoding setting of the research pipeline applies unchanged.

Caches (in ``cfg.artifacts_dir``, rebuilt only for new or changed videos):
    hands.pt   raw MediaPipe hand + pose landmarks per video (shared with lesco.hands)
    active.pt  per-frame "signer is moving" mask (motion energy), used to find the sign
               inside a dictionary clip
"""
from __future__ import annotations

import math
import os
from dataclasses import replace
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch
from tqdm import tqdm

from ..config import Config
from ..features import file_stat, list_sign_items, step_mask_from_frames
from ..hands import (HAND_VERSION, HandExtractor, _assign_sides, build_hands_cache, hand_key,
                     step_features)
from ..video import active_mask, motion_energy, read_video

TUBELET = 2                    # frames per time step
EXTRACT_SIZE = 512             # side of the signer crop MediaPipe sees (offline path)

# Feature sets compared in E19; the default is the best one.
FEATURE_SETS = {
    "hands": {"face_zones": False, "two_hand": False},
    "hands+zones": {"face_zones": True, "two_hand": False},
    "hands+zones+2h": {"face_zones": True, "two_hand": True},
}
DEFAULT_FEATURES = "hands+zones+2h"


def system_config(features: str = DEFAULT_FEATURES, **overrides) -> Config:
    """Research config switched to landmarks only (no V-JEPA block)."""
    if features not in FEATURE_SETS:
        raise ValueError(f"unknown feature set {features!r}; choose from {list(FEATURE_SETS)}")
    cfg = Config(use_visual=False, use_hands=True, device="cpu", **FEATURE_SETS[features])
    return replace(cfg, **overrides)


def n_steps(n_frames: int) -> int:
    return max(1, math.ceil(n_frames / TUBELET))


def step_times(times: np.ndarray) -> np.ndarray:
    """Start time of every two-frame step (same as the V-JEPA encoder grid)."""
    n = n_steps(len(times))
    pad = n * TUBELET - len(times)
    t = np.concatenate([times, np.repeat(times[-1:], pad)]) if pad > 0 else np.asarray(times)
    return t[: n * TUBELET].reshape(n, TUBELET)[:, 0].astype(np.float32)


def step_active(frame_active: np.ndarray) -> np.ndarray:
    return step_mask_from_frames(np.asarray(frame_active, bool), n_steps(len(frame_active)), TUBELET)


# ----------------------------------------------------------------- hand motion
def hand_speed(hands: np.ndarray, pose: np.ndarray, fps: float, smooth: int = 5) -> np.ndarray:
    """[T] speed of the fastest hand, in shoulder widths per second.

    Mean displacement of the wrist and the five fingertips between consecutive frames,
    normalised by the shoulder width, so it does not depend on the camera distance.
    Frames without a hand count as still. Used to tell signing from hands that are only
    held up (live gate) and evaluated in RESEARCH_LOG E20.
    """
    T = len(hands)
    sw = np.linalg.norm(pose[:, 11, :2] - pose[:, 12, :2], axis=1)
    width = float(np.nanmedian(sw)) if not np.all(np.isnan(sw)) else 0.3
    sw = np.where(np.isnan(sw) | (sw < 1e-3), width, sw)
    pts = [0, 4, 8, 12, 16, 20]
    speed = np.zeros(T, np.float32)
    for s in range(hands.shape[1]):
        P = hands[:, s][:, pts, :2]                                   # [T, 6, 2]
        d = np.linalg.norm(np.diff(P, axis=0), axis=-1).mean(1)       # [T-1]
        d = np.concatenate([[0.0], d]) / sw * fps
        speed = np.maximum(speed, np.nan_to_num(d, nan=0.0))
    if smooth > 1 and T > 1:
        speed = np.convolve(speed, np.ones(smooth) / smooth, mode="same").astype(np.float32)
    return speed


# ------------------------------------------------------------------- caches
def active_cache_path(cfg: Config) -> Path:
    return cfg.artifacts_dir / "active.pt"


def build_active_cache(cfg: Config, items: list[tuple]) -> dict:
    """Per-frame motion mask of every (key, path, start, end) item, on the same frames
    (fps, signer crop, time span) as the landmarks."""
    p = active_cache_path(cfg)
    sig = {"fps": cfg.target_fps, "threshold": cfg.motion_threshold, "resize": cfg.resize_mode}
    cache = torch.load(p, weights_only=False) if p.exists() else {}
    if cache.get("signature") != sig:
        cache = {"signature": sig, "videos": {}}
    todo = [it for it in items if cache["videos"].get(it[0], {}).get("stat") != file_stat(it[1])]
    for key, path, start, end in tqdm(todo, desc="motion masks", disable=not todo):
        try:
            v = read_video(path, 96, cfg.resize_mode, cfg.target_fps, start=start, end=end)
        except IOError as exc:
            print(f"  ! {path}: {exc}")
            continue
        cache["videos"][key] = {"stat": file_stat(path),
                                "frames": active_mask(motion_energy(v.frames), cfg.motion_threshold, pad=2)}
    if todo:
        cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
        torch.save(cache, p)
    return cache


# --------------------------------------------------------------- featurizer
class Featurizer:
    """Landmarks -> per-step features, standardised with dictionary statistics."""

    def __init__(self, face_zones: bool, two_hand: bool, closure: bool = False,
                 mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.face, self.two, self.close = face_zones, two_hand, closure
        self.mean, self.std = mean, std

    @classmethod
    def from_config(cls, cfg: Config) -> "Featurizer":
        return cls(cfg.face_zones, cfg.two_hand, cfg.closure)

    def raw(self, landmarks: dict) -> np.ndarray:
        """``landmarks``: {"hands": [T,2,21,3], "pose": [T,33,4]} in square-image
        coordinates -> [steps, D] unstandardised features."""
        T = len(landmarks["hands"])
        return step_features(landmarks, n_steps(T), TUBELET, face=self.face, two=self.two, close=self.close)

    def fit(self, raw_seqs: list[np.ndarray], actives: list[np.ndarray]) -> "Featurizer":
        stacked = np.concatenate([h[a] if a.any() else h for h, a in zip(raw_seqs, actives)])
        self.mean, self.std = stacked.mean(0), stacked.std(0) + 1e-3
        return self

    def __call__(self, raw_steps: np.ndarray) -> np.ndarray:
        return ((raw_steps - self.mean) / self.std).astype(np.float32)

    def state(self) -> dict:
        return {"face_zones": self.face, "two_hand": self.two, "closure": self.close,
                "mean": self.mean, "std": self.std}

    @classmethod
    def from_state(cls, s: dict) -> "Featurizer":
        return cls(s["face_zones"], s["two_hand"], s.get("closure", False), s["mean"], s["std"])


# --------------------------------------------------------------- dictionary
def build_bank(cfg: Config, log=print) -> dict:
    """Every dictionary example (LESCO-Signs, with label aliases and sign_segments.json
    splits) as raw step features + active-step mask. MediaPipe and the motion masks run
    only for videos that are new or changed since the last call."""
    items = list_sign_items(cfg)
    tuples = [(key, Path(path), s, e) for _, path, s, e, key in items]
    hands = build_hands_cache(cfg, tuples)
    act = build_active_cache(cfg, tuples)
    feat = Featurizer.from_config(cfg)
    bank = {"labels": [], "keys": [], "paths": [], "spans": [], "raw": [], "actives": [], "speed": [], "skipped": []}
    for label, path, s, e, key in items:
        r, a = hands["videos"].get(key), act["videos"].get(key)
        if r is None or a is None or len(r["times"]) < 6:
            bank["skipped"].append(key)
            continue
        fa = np.asarray(a["frames"], bool)
        T = len(r["times"])
        fa = np.concatenate([fa, np.repeat(fa[-1:], max(0, T - len(fa)))])[:T]
        bank["labels"].append(label)
        bank["keys"].append(key)
        bank["paths"].append(str(path))
        bank["spans"].append((s, e))
        bank["raw"].append(feat.raw(r))
        bank["actives"].append(step_active(fa))
        bank["speed"].append(hand_speed(r["hands"], r["pose"], cfg.target_fps))
    log(f"Dictionary: {len(bank['labels'])} examples, {len(set(bank['labels']))} signs"
        + (f" ({len(bank['skipped'])} unreadable: {', '.join(bank['skipped'])})" if bank["skipped"] else ""))
    return bank


def cached_landmarks(cfg: Config, path: Path) -> dict:
    """Landmarks of a dataset video through the shared cache (sentence evaluation)."""
    cache = build_hands_cache(cfg, [Path(path)])
    r = cache["videos"].get(hand_key(path))
    if r is None:
        raise IOError(f"MediaPipe failed on {path}")
    return r


# --------------------------------------------------------- any video (upload)
def extract_video(path: str | Path, cfg: Config) -> dict:
    """Offline path for one video, identical to how the dictionary was processed:
    decode at 15 fps, crop the signing space, MediaPipe hands + pose, motion mask.

    Returns {"hands", "pose", "times", "active" (per frame), "duration",
    "display": per-frame hand landmarks in full-frame coordinates (for drawing)}."""
    import mediapipe as mp
    video = read_video(path, EXTRACT_SIZE, cfg.resize_mode, cfg.target_fps)
    hand_lm, pose_lm = HandExtractor(EXTRACT_SIZE)._landmarkers()
    T = len(video.frames)
    hands = np.full((T, 2, 21, 3), np.nan, np.float32)
    pose = np.full((T, 33, 4), np.nan, np.float32)
    with hand_lm, pose_lm:
        for t, frame in enumerate(video.frames):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
            ts = int(round(float(video.times[t]) * 1000)) + t
            pr = pose_lm.detect_for_video(img, ts)
            if pr.pose_landmarks:
                pose[t] = [(p.x, p.y, p.z, p.visibility) for p in pr.pose_landmarks[0]]
            hr = hand_lm.detect_for_video(img, ts)
            found = [np.array([(p.x, p.y, p.z) for p in lm], np.float32) for lm in hr.hand_landmarks]
            for slot, lm in _assign_sides(found, pose[t]):
                hands[t, slot] = lm
    active = active_mask(motion_energy(video.frames), cfg.motion_threshold, pad=2)
    return {"hands": hands, "pose": pose, "times": video.times, "active": active,
            "duration": float(video.duration), "display": _to_display(hands, video), "version": HAND_VERSION}


def _to_display(hands: np.ndarray, video) -> dict:
    """Crop-normalised hand landmarks -> fractions of the original frame (for an overlay
    on the playing video)."""
    import cv2
    cap = cv2.VideoCapture(str(video.path))
    W, H = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not W or not H or video.box is None:
        return {"times": [], "hands": []}
    work = 540 if H > 540 else H                     # read_video works at 540 px height
    scale = H / work
    x0, y0, side = video.box
    xy = hands[..., :2].copy()
    xy[..., 0] = (xy[..., 0] * side + x0) * scale / W
    xy[..., 1] = (xy[..., 1] * side + y0) * scale / H
    out = []
    for f in xy:
        out.append([None if np.isnan(h[0, 0]) else np.round(h, 4).tolist() for h in f])
    return {"times": np.round(video.times, 3).tolist(), "hands": out}


def square_landmarks(hands: np.ndarray, pose: np.ndarray, W: int, H: int):
    """Landmarks normalised to a WxH camera frame -> one common unit for x, y and z
    (fractions of the frame height), as in the square signer crop. All features are
    relative to the shoulders, so only the aspect ratio matters."""
    h, p = hands.copy(), pose.copy()
    for a in (h, p):
        a[..., 0] *= W / H
        a[..., 2] *= W / H
    return h, p
