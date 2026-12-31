"""Face channel: MediaPipe Face Landmarker -> facial expression and head pose per step.

LESCO, like other sign languages, uses non-manual features: eyebrows, eyes, mouth, cheeks
and head movement carry part of the meaning (pain, intensity, questions, some lexical
signs). The hand channel only sees where the hand is relative to the face (``face_zones``,
from the pose points). This block describes the face itself.

Per frame (``cfg.face_expr``):
    blendshapes  51 ARKit-style expression coefficients from MediaPipe (browDown, jawOpen,
                 mouthFrown, cheekPuff, eyeSquint, ...; the "neutral" coefficient is dropped)
    head pose    yaw, pitch, roll (radians) from the facial transformation matrix     (3)
    head motion  frame-to-frame change of yaw / pitch / roll (nods, head shakes)       (3)
    present      1 if a face was detected (or interpolated)                            (1)
Frames are the same as the hand channel's (signer crop, 512 px, 15 fps). Raw outputs are
cached in ``artifacts/face.pt``; the features are computed from them on the fly.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .config import PROJECT_ROOT, Config
from .video import read_video

FACE_MODEL = PROJECT_ROOT / "models" / "face_landmarker.task"
FACE_RAW_VERSION = "r1"      # bump when the raw extraction changes
EXPR_VERSION = "e1"          # bump when the features computed from it change
N_BLEND = 51
EXPR_DIM = N_BLEND + 3 + 3 + 1


class FaceExtractor:
    def __init__(self, size: int = 512):
        self.size = size

    def _landmarker(self):
        from mediapipe.tasks.python import BaseOptions, vision as v
        return v.FaceLandmarker.create_from_options(v.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(FACE_MODEL)), running_mode=v.RunningMode.VIDEO,
            num_faces=1, output_face_blendshapes=True, output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3, min_tracking_confidence=0.3))

    def extract_frames(self, frames, times, lm) -> dict:
        import mediapipe as mp
        T = len(frames)
        blend = np.full((T, N_BLEND), np.nan, np.float32)
        pose = np.full((T, 3), np.nan, np.float32)
        for t, frame in enumerate(frames):
            img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
            r = lm.detect_for_video(img, int(round(float(times[t]) * 1000)) + t)
            if r.face_blendshapes:
                blend[t] = [c.score for c in r.face_blendshapes[0][1:]]       # drop "_neutral"
                pose[t] = head_angles(np.asarray(r.facial_transformation_matrixes[0]))
        return {"blend": blend, "head": pose, "times": np.asarray(times), "version": FACE_RAW_VERSION}

    def extract(self, path: Path, cfg: Config, start=None, end=None) -> dict:
        from .features import file_stat
        video = read_video(path, self.size, cfg.resize_mode, cfg.target_fps, start=start, end=end)
        with self._landmarker() as lm:
            out = self.extract_frames(video.frames, video.times, lm)
        out["stat"] = file_stat(path)
        return out


def head_angles(M: np.ndarray) -> np.ndarray:
    """Yaw, pitch, roll (radians) of a 4x4 face transformation matrix."""
    R = M[:3, :3] / (np.linalg.norm(M[:3, :3], axis=0, keepdims=True) + 1e-8)
    yaw = np.arcsin(-np.clip(R[2, 0], -1, 1))
    pitch = np.arctan2(R[2, 1], R[2, 2])
    roll = np.arctan2(R[1, 0], R[0, 0])
    return np.array([yaw, pitch, roll], np.float32)


# ------------------------------------------------------------------------ cache
def face_cache_path(cfg: Config) -> Path:
    return cfg.artifacts_dir / "face.pt"


def load_face_cache(cfg: Config) -> dict:
    p = face_cache_path(cfg)
    if p.exists():
        c = torch.load(p, map_location="cpu", weights_only=False)
        if c.get("version") == FACE_RAW_VERSION and c.get("fps") == cfg.target_fps:
            return c
    return {"version": FACE_RAW_VERSION, "fps": cfg.target_fps, "videos": {}}


def build_face_cache(cfg: Config, items: list) -> dict:
    """``items``: (key, path, start, end) tuples, as for the hand cache."""
    from .hands import _item, _stale
    cache = load_face_cache(cfg)
    todo = [it for it in map(_item, items) if _stale(cache, it[0], it[1])]
    if todo:
        ex = FaceExtractor()
        for key, p, start, end in tqdm(todo, desc="MediaPipe face"):
            try:
                cache["videos"][key] = ex.extract(Path(p), cfg, start, end)
            except Exception as e:      # noqa: BLE001
                print(f"  ! {p}: {e}")
        torch.save(cache, face_cache_path(cfg))
    return cache


# --------------------------------------------------------------------- features
def expr_frame_features(raw: dict) -> np.ndarray:
    """[T, EXPR_DIM] NaN-free expression features of one video."""
    from .hands import _interp_gaps
    blend = _interp_gaps(raw["blend"])
    head = _interp_gaps(raw["head"])
    present = ~np.isnan(blend[:, 0])
    T = len(blend)
    out = np.zeros((T, EXPR_DIM), np.float32)
    if not present.any():
        return out
    # head pose relative to the video's median (camera angle and posture differ per signer)
    head = head - np.nanmedian(head, 0)
    dhead = np.zeros_like(head)
    dhead[1:] = head[1:] - head[:-1]
    out[:, :N_BLEND] = np.nan_to_num(blend)
    out[:, N_BLEND:N_BLEND + 3] = np.nan_to_num(head)
    out[:, N_BLEND + 3:N_BLEND + 6] = np.nan_to_num(dhead)
    out[:, -1] = present
    return out


def expr_step_features(raw: dict, n_steps: int, tubelet: int = 2) -> np.ndarray:
    f = expr_frame_features(raw)
    need = n_steps * tubelet
    if len(f) < need:
        f = np.concatenate([f, np.repeat(f[-1:], need - len(f), 0)]) if len(f) else np.zeros((need, EXPR_DIM), np.float32)
    return f[:need].reshape(n_steps, tubelet, -1).mean(1)
