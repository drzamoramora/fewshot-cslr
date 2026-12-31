"""Hand channel: MediaPipe hand + pose landmarks -> per-step hand-shape features.

V-JEPA sees the signer at 384 px, where a hand covers ~4x4 of 576 patches, so signs that
share the arm movement but differ in hand shape (``yo`` = index pointing at the chest,
``mi`` = flat palm on the chest) get almost the same embedding. This module adds an
explicit hand-shape / hand-location description aligned with the V-JEPA time steps.

Raw landmarks are cached per video (``artifacts/hands.pt``); the features are computed
from them on the fly, so the feature design can change without re-running MediaPipe.

Per frame and per hand (dominant first, then non-dominant):
    shape     20 landmarks relative to the wrist, scaled by wrist->middle-MCP   (60)
    extension tip-to-wrist / MCP-to-wrist for the 5 fingers                     (5)
    palm      palm normal (index-MCP x pinky-MCP)                                (3)
    location  wrist and index tip relative to the shoulder centre / width        (4)
    motion    wrist and index-tip velocity; over ~0.6 s and ~1.1 s windows: signed
              turning (circular movement, e.g. ``ellos`` vs ``ahi``), straightness
              and path length; net direction of the index tip over ~1.1 s       (12)
    present   1 if the hand was detected (or interpolated)                       (1)
Optional body-zone block (``cfg.face_zones``), appended after both hands, per hand (16):
    face-relative  index tip and hand centre relative to the nose (shoulder widths) (4)
    height         index tip and hand centre: 0 = nose, 1 = shoulder line, 2 = chest (2)
    face contact   smallest distance of index tip / thumb tip / hand centre to the face (1)
    zones          soft membership (Gaussian of the distance) of the hand to forehead,
                   eyes, nose, mouth, chin, side of the head (ears), neck, chest, abdomen (9)
Optional two-hand block (``cfg.two_hand``), appended last (7):
    contact        smallest distance between any landmarks of the two hands (shoulder widths)
                   and a soft contact indicator (hands touching / gripping, e.g. ``esposo``)
    relation       non-dominant wrist relative to the dominant wrist (dx, dy)
    both present   1 if both hands are visible
    pinch          thumb-tip to index-tip gap of each hand (e.g. the earring of ``esposa``)
Optional hand-closure block (``cfg.closure``), appended last (8):
    openness       mean fingertip-to-palm-centre distance / hand size, per hand
    closing        change of openness over ~0.27 s and ~0.53 s (centred), per hand
    close-on-hit   contact between the hands x closing speed of the dominant hand
                   (``atropellar``: V hand closes into a fist as it hits the index finger)
    asymmetry      (dominant - non-dominant wrist speed) / sum: one hand moves, the other
                   holds still (``atropellar``) vs both move (``chocar``)
Face anchors come from the MediaPipe pose landmarks already in the cache (nose, eyes,
mouth corners, ears), so no re-extraction is needed.
The dominant hand is the one that moves most in the video, and x is mirrored so that it
always appears on the same side: left-handed signers and mirrored cameras look alike.
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import torch
from tqdm import tqdm

from .config import PROJECT_ROOT, Config
from .video import read_video

HAND_MODEL = PROJECT_ROOT / "models" / "hand_landmarker.task"
POSE_MODEL = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
HAND_VERSION = "v1"          # bump when the raw extraction changes
FINGERS = [(4, 2), (8, 5), (12, 9), (16, 13), (20, 17)]   # (tip, base) per finger
FEATURE_VERSION = "f3"       # bump when the features computed from the landmarks change
MOTION_WINDOWS = (4, 8)      # frames on each side (15 fps): ~0.6 s and ~1.1 s windows
PER_HAND = 60 + 5 + 3 + 4 + 12 + 1
DIM = 2 * PER_HAND
FACE_VERSION = "z1"          # body-zone block version (only used when cfg.face_zones)
ZONES = ["forehead", "eyes", "nose", "mouth", "chin", "ear", "neck", "chest", "abdomen"]
FACE_PER_HAND = 4 + 2 + 1 + len(ZONES)
FACE_DIM = 2 * FACE_PER_HAND
TWO_VERSION = "h1"           # two-hand block version (only used when cfg.two_hand)
TWO_DIM = 7
CLOSE_VERSION = "c1"         # hand-closure block version (only used when cfg.closure)
CLOSE_DIM = 8


# ------------------------------------------------------------------- extraction
class HandExtractor:
    def __init__(self, size: int = 512):
        from mediapipe.tasks.python import BaseOptions, vision
        self.vision, self.BaseOptions = vision, BaseOptions
        self.size = size

    def _landmarkers(self):
        v, B = self.vision, self.BaseOptions
        hand = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
            base_options=B(model_asset_path=str(HAND_MODEL)), running_mode=v.RunningMode.VIDEO,
            num_hands=2, min_hand_detection_confidence=0.3, min_hand_presence_confidence=0.3,
            min_tracking_confidence=0.3))
        pose = v.PoseLandmarker.create_from_options(v.PoseLandmarkerOptions(
            base_options=B(model_asset_path=str(POSE_MODEL)), running_mode=v.RunningMode.VIDEO,
            num_poses=1))
        return hand, pose

    def extract(self, path: Path, cfg: Config, start=None, end=None) -> dict:
        """Landmarks on the same frames (fps, signer crop, time span) that V-JEPA sees."""
        import mediapipe as mp
        from .features import file_stat
        video = read_video(path, self.size, cfg.resize_mode, cfg.target_fps, start=start, end=end)
        hand_lm, pose_lm = self._landmarkers()
        T = len(video.frames)
        hands = np.full((T, 2, 21, 3), np.nan, np.float32)      # slot 0/1 = body side R/L
        pose = np.full((T, 33, 4), np.nan, np.float32)          # x, y, z, visibility
        with hand_lm, pose_lm:
            for t, frame in enumerate(video.frames):
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
                ts = int(round(float(video.times[t]) * 1000)) + t   # strictly increasing
                pr = pose_lm.detect_for_video(img, ts)
                if pr.pose_landmarks:
                    pose[t] = [(p.x, p.y, p.z, p.visibility) for p in pr.pose_landmarks[0]]
                hr = hand_lm.detect_for_video(img, ts)
                found = [np.array([(p.x, p.y, p.z) for p in lm], np.float32) for lm in hr.hand_landmarks]
                for slot, lm in _assign_sides(found, pose[t]):
                    hands[t, slot] = lm
        return {"hands": hands, "pose": pose, "times": video.times, "version": HAND_VERSION,
                "stat": file_stat(path)}


def _assign_sides(found: list[np.ndarray], pose: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Match detected hands to the body's right (16) / left (15) wrist; fallback by x."""
    if not found:
        return []
    if not np.isnan(pose[15, 0]):
        wr = pose[[16, 15], :2]
        if len(found) == 1:
            d = np.linalg.norm(wr - found[0][0, :2], axis=1)
            return [(int(d.argmin()), found[0])]
        a, b = found[:2]
        cost_same = np.linalg.norm(wr[0] - a[0, :2]) + np.linalg.norm(wr[1] - b[0, :2])
        cost_swap = np.linalg.norm(wr[0] - b[0, :2]) + np.linalg.norm(wr[1] - a[0, :2])
        return [(0, a), (1, b)] if cost_same <= cost_swap else [(0, b), (1, a)]
    # no pose: the person's right hand is on the image left (non-mirrored camera)
    found = sorted(found[:2], key=lambda lm: lm[0, 0])
    return [(0, found[0])] if len(found) == 1 else [(0, found[0]), (1, found[1])]


# ------------------------------------------------------------------------ cache
def hands_cache_path(cfg: Config) -> Path:
    return cfg.artifacts_dir / "hands.pt"


def load_hands_cache(cfg: Config) -> dict:
    p = hands_cache_path(cfg)
    if p.exists():
        c = torch.load(p, map_location="cpu", weights_only=False)
        if c.get("version") == HAND_VERSION and c.get("fps") == cfg.target_fps:
            return c
    return {"version": HAND_VERSION, "fps": cfg.target_fps, "videos": {}}


def hand_key(path: str | Path) -> str:
    from .features import nfc
    p = Path(path)
    return nfc(f"{p.parent.name}/{p.name}")


def _item(x):
    """(key, path, start, end) from a path or an already-built item."""
    return x if isinstance(x, tuple) else (hand_key(x), Path(x), None, None)


def _stale(cache: dict, key: str, path) -> bool:
    from .features import file_stat
    r = cache["videos"].get(key)
    return r is None or r.get("stat") != file_stat(path)


def build_hands_cache(cfg: Config, items: list) -> dict:
    """``items``: paths, or (key, path, start, end) tuples for parts of a video."""
    cache = load_hands_cache(cfg)
    todo = [it for it in map(_item, items) if _stale(cache, it[0], it[1])]
    if todo:
        ex = HandExtractor()
        for key, p, start, end in tqdm(todo, desc="MediaPipe hands"):
            try:
                cache["videos"][key] = ex.extract(Path(p), cfg, start, end)
            except Exception as e:      # noqa: BLE001
                print(f"  ! {p}: {e}")
        torch.save(cache, hands_cache_path(cfg))
    return cache


# --------------------------------------------------------------------- features
def _interp_gaps(x: np.ndarray, max_gap: int = 4) -> np.ndarray:
    """Linear interpolation over short runs of NaN frames (axis 0)."""
    x = x.copy()
    ok = ~np.isnan(x.reshape(len(x), -1)[:, 0])
    idx = np.flatnonzero(ok)
    if len(idx) < 2:
        return x
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            for k in range(a + 1, b):
                w = (k - a) / (b - a)
                x[k] = (1 - w) * x[a] + w * x[b]
    return x


def _motion(tip: np.ndarray, wrist: np.ndarray, windows=MOTION_WINDOWS) -> np.ndarray:
    """[T, 12] velocity + multi-scale turning / straightness / path + net direction from
    body-normalised trajectories ([T, 2], NaN where the hand is missing)."""
    T = len(tip)
    vel = lambda p: np.nan_to_num(np.diff(p, axis=0, prepend=p[:1]))
    vt, vw = vel(tip), vel(wrist)
    speed = np.linalg.norm(vt, axis=1)
    ang = np.arctan2(vt[:, 1], vt[:, 0])
    out = np.zeros((T, 12), np.float32)
    out[:, 0:2], out[:, 2:4] = vt, vw
    for t in range(T):
        for w_i, win in enumerate(windows):
            a, b = max(0, t - win), min(T, t + win + 1)
            path = speed[a + 1:b].sum()
            ok = ~np.isnan(tip[a:b, 0])
            d = tip[a:b][ok][-1] - tip[a:b][ok][0] if ok.sum() > 1 else np.zeros(2)
            moving = speed[a + 1:b] > 0.02
            th = ang[a + 1:b][moving]
            c = 4 + 3 * w_i
            out[t, c] = np.diff(np.unwrap(th)).sum() / (2 * np.pi) if len(th) > 2 else 0.0
            out[t, c + 1] = np.linalg.norm(d) / (path + 1e-3) if path > 0.02 else 1.0
            out[t, c + 2] = path
            if w_i == len(windows) - 1:                    # net direction, longest window
                out[t, 10:12] = d
    return out


def _fill(x: np.ndarray, default: np.ndarray) -> np.ndarray:
    """Replace NaN rows of a [T, 2] track by its median (or ``default``)."""
    med = np.nanmedian(x, 0) if not np.all(np.isnan(x[:, 0])) else default
    return np.where(np.isnan(x), med, x)


def _anchors(pose: np.ndarray, centre: np.ndarray, width: np.ndarray) -> dict:
    """Per-frame body anchors [T, 2] (image coordinates) from the pose landmarks."""
    d = np.array([0.5, 0.3])
    nose = _fill(pose[:, 0, :2], d)
    eyes = _fill((pose[:, 2, :2] + pose[:, 5, :2]) / 2, d)
    mouth = _fill((pose[:, 9, :2] + pose[:, 10, :2]) / 2, d)
    down = mouth - eyes                                     # face axis, eye line -> mouth
    chin = mouth + 0.8 * down
    w = width[:, None]
    return {"forehead": eyes - 1.0 * down, "eyes": eyes, "nose": nose, "mouth": mouth, "chin": chin,
            "ear_r": _fill(pose[:, 8, :2], d), "ear_l": _fill(pose[:, 7, :2], d),
            "neck": (chin + centre) / 2, "chest": centre + np.array([0, 0.45]) * w,
            "abdomen": centre + np.array([0, 1.1]) * w}


def _face_block(L: np.ndarray, A: dict, centre: np.ndarray, width: np.ndarray, mirror: float) -> np.ndarray:
    """[n, FACE_PER_HAND] body-zone features for the frames where the hand is present.
    ``L``: hand landmarks [n, 21, 3] (x not mirrored), ``A``: anchors at those frames."""
    w = width[:, None]
    tip, thumb, ctr = L[:, 8, :2], L[:, 4, :2], L[:, 9, :2]
    rel = lambda p: (p - A["nose"]) / w * np.array([mirror, 1.0])
    span = np.maximum(centre[:, 1] - A["nose"][:, 1], 1e-3)
    height = lambda p: (p[:, 1] - A["nose"][:, 1]) / span
    dist = lambda a: np.min([np.linalg.norm(p - a, axis=1) for p in (tip, thumb, ctr)], 0) / width
    face_pts = ["forehead", "eyes", "nose", "mouth", "chin", "ear_r", "ear_l"]
    contact = np.min([dist(A[k]) for k in face_pts], 0)
    zones = []
    for z in ZONES:
        dz = np.minimum(dist(A["ear_r"]), dist(A["ear_l"])) if z == "ear" else dist(A[z])
        sigma = 0.12 if z not in ("neck", "chest", "abdomen") else 0.3
        zones.append(np.exp(-0.5 * (dz / sigma) ** 2))
    return np.concatenate([rel(tip), rel(ctr), height(tip)[:, None], height(ctr)[:, None],
                           contact[:, None], np.stack(zones, 1)], 1).astype(np.float32)


def _two_hand_block(hands: np.ndarray, order: list[int], mirror: float, width: np.ndarray) -> np.ndarray:
    """[T, TWO_DIM] relation between the two hands (zeros where a hand is missing)."""
    T = len(hands)
    out = np.zeros((T, TWO_DIM), np.float32)
    D, N = hands[:, order[0]], hands[:, order[1]]                  # dominant, non-dominant
    for j, L in enumerate((D, N)):                                 # pinch: thumb tip - index tip
        ok = ~np.isnan(L[:, 0, 0])
        out[ok, 5 + j] = np.linalg.norm(L[ok, 4, :2] - L[ok, 8, :2], axis=1) / width[ok]
    both = ~np.isnan(D[:, 0, 0]) & ~np.isnan(N[:, 0, 0])
    if both.any():
        d = np.min(np.linalg.norm(D[both, :, None, :2] - N[both, None, :, :2], axis=-1), axis=(1, 2)) / width[both]
        out[both, 0] = d
        out[both, 1] = np.exp(-0.5 * (d / 0.08) ** 2)
        out[both, 2:4] = (N[both, 0, :2] - D[both, 0, :2]) / width[both, None] * np.array([mirror, 1.0])
        out[both, 4] = 1.0
    return out


def _closure_block(hands: np.ndarray, order: list[int], width: np.ndarray) -> np.ndarray:
    """[T, CLOSE_DIM] hand opening / closing dynamics (zeros where a hand is missing)."""
    T = len(hands)
    out = np.zeros((T, CLOSE_DIM), np.float32)
    PALM = [0, 5, 9, 13, 17]

    def shift_diff(x, w):                                          # x[t+w] - x[t-w], edge-clamped
        i = np.arange(T)
        return x[np.minimum(i + w, T - 1)] - x[np.maximum(i - w, 0)]

    opens, closing_dom = [], None
    for j, s in enumerate(order):
        L = hands[:, s]
        ok = ~np.isnan(L[:, 0, 0])
        o = np.full(T, np.nan)
        if ok.any():
            ctr = L[ok][:, PALM].mean(1)                           # 3-D: robust to hand rotation
            size = np.linalg.norm(L[ok, 9] - L[ok, 0], axis=1) + 1e-6
            o[ok] = np.clip(np.mean([np.linalg.norm(L[ok, t] - ctr, axis=1) for t in (8, 12, 16, 20)], 0)
                            / size, 0.0, 2.5)
        of = _fill(np.stack([o, o], 1), np.array([0.0, 0.0]))[:, 0] if ok.any() else np.zeros(T)
        d2, d4 = shift_diff(of, 2), shift_diff(of, 4)
        out[ok, 3 * j] = of[ok]
        out[ok, 3 * j + 1] = d2[ok]
        out[ok, 3 * j + 2] = d4[ok]
        opens.append(ok)
        if j == 0:
            closing_dom = np.maximum(0.0, -d4)
    D, N = hands[:, order[0]], hands[:, order[1]]
    both = opens[0] & opens[1]
    if both.any():
        d = np.min(np.linalg.norm(D[both, :, None, :2] - N[both, None, :, :2], axis=-1), axis=(1, 2)) / width[both]
        out[both, 6] = np.exp(-0.5 * (d / 0.1) ** 2) * closing_dom[both]
        sp = []
        for L in (D, N):
            w = _fill(L[:, 0, :2].copy(), np.array([0.5, 0.5]))
            v = np.linalg.norm(np.diff(w, axis=0, prepend=w[:1]), axis=1) / width
            sp.append(np.convolve(v, np.ones(9) / 9, mode="same"))
        out[both, 7] = ((sp[0] - sp[1]) / (sp[0] + sp[1] + 1e-3))[both]
    return out


def frame_features(raw: dict, face: bool = False, two: bool = False, close: bool = False) -> np.ndarray:
    """[T, DIM (+ FACE_DIM) (+ TWO_DIM)] features (NaN-free) from the raw landmarks of one video."""
    hands = np.stack([_interp_gaps(raw["hands"][:, s]) for s in range(2)], 1)   # [T,2,21,3]
    pose = raw["pose"]
    T = len(hands)
    sh_c = (pose[:, 11, :2] + pose[:, 12, :2]) / 2
    sh_w = np.linalg.norm(pose[:, 11, :2] - pose[:, 12, :2], axis=1)
    centre = np.nanmedian(sh_c, 0) if not np.all(np.isnan(sh_c)) else np.array([0.5, 0.5])
    width = float(np.nanmedian(sh_w)) if not np.all(np.isnan(sh_w)) else 0.3
    centre = np.where(np.isnan(sh_c), centre, sh_c)
    width = np.where(np.isnan(sh_w) | (sh_w < 1e-3), width, sh_w)

    # dominant hand = the one whose wrist moves most; mirror so it sits on the +x side
    motion = []
    for s in range(2):
        w = hands[:, s, 0, :2]
        d = np.linalg.norm(np.diff(w, axis=0), axis=1)
        motion.append(np.nansum(d) + 0.01 * np.sum(~np.isnan(w[:, 0])))
    dom = int(np.argmax(motion))
    order = [dom, 1 - dom]
    dx = np.nanmedian(hands[:, dom, 0, 0] - centre[:, 0]) if not np.all(np.isnan(hands[:, dom, 0, 0])) else 1.0
    mirror = 1.0 if (np.isnan(dx) or dx >= 0) else -1.0

    out = np.zeros((T, DIM + (FACE_DIM if face else 0) + (TWO_DIM if two else 0)
                    + (CLOSE_DIM if close else 0)), np.float32)
    A = _anchors(pose, centre, width) if face else None
    for k, s in enumerate(order):
        L = hands[:, s].copy()                                 # [T,21,3]
        present = ~np.isnan(L[:, 0, 0])
        if not present.any():
            continue
        L = L[present]
        L[..., 0] *= mirror
        P = L - L[:, :1]
        scale = np.linalg.norm(P[:, 9], axis=1, keepdims=True) + 1e-6
        P = P / scale[..., None]
        ext = np.stack([np.linalg.norm(P[:, t], axis=1) / (np.linalg.norm(P[:, b], axis=1) + 1e-6)
                        for t, b in FINGERS], 1)
        n = np.cross(P[:, 5], P[:, 17])
        n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-6)
        c = centre[present] * np.array([mirror, 1.0])
        wd = width[present][:, None]
        loc = np.concatenate([(L[:, 0, :2] - c) / wd, (L[:, 8, :2] - c) / wd], 1)
        full = np.full((T, 4), np.nan, np.float32)        # body-normalised wrist, index tip
        full[present] = loc
        mot = _motion(full[:, 2:4], full[:, 0:2])[present]
        f = np.concatenate([P[:, 1:].reshape(len(P), -1), ext, n, loc, mot, np.ones((len(P), 1))], 1)
        out[present, k * PER_HAND:(k + 1) * PER_HAND] = f
        if face:
            Ap = {n: a[present] for n, a in A.items()}
            out[present, DIM + k * FACE_PER_HAND:DIM + (k + 1) * FACE_PER_HAND] = \
                _face_block(L * np.array([mirror, 1.0, 1.0]) if mirror < 0 else L, Ap,
                            centre[present], width[present], mirror)
    if two:
        a = DIM + (FACE_DIM if face else 0)
        out[:, a:a + TWO_DIM] = _two_hand_block(hands, order, mirror, width)
    if close:
        out[:, -CLOSE_DIM:] = _closure_block(hands, order, width)
    return out


def step_features(raw: dict, n_steps: int, tubelet: int = 2, face: bool = False, two: bool = False,
                  close: bool = False) -> np.ndarray:
    """Average the frame features over each V-JEPA step (``tubelet`` frames)."""
    f = frame_features(raw, face, two, close)
    T = len(f)
    need = n_steps * tubelet
    if T < need:
        f = np.concatenate([f, np.repeat(f[-1:], need - T, 0)])
    return f[:need].reshape(n_steps, tubelet, -1).mean(1)


class HandFeaturizer:
    """Standardises hand features with dictionary statistics and scales the block so its
    average norm is ``weight`` x the average norm of the V-JEPA block."""

    def __init__(self, cfg: Config, bank: dict, jepa_seqs: list[np.ndarray]):
        self.cfg = cfg
        self.cache = load_hands_cache(cfg)
        items = [(k, Path(p), s, e) for k, p, (s, e) in zip(bank["keys"], bank["paths"], bank["spans"])]
        if any(_stale(self.cache, k, p) for k, p, _, _ in items):
            self.cache = build_hands_cache(cfg, items)
        self.face = getattr(cfg, "face_zones", False)
        self.two = getattr(cfg, "two_hand", False)
        self.close = getattr(cfg, "closure", False)
        self.expr = getattr(cfg, "face_expr", False)
        self.face_cache = None
        if self.expr:                                   # facial expression block (lesco/face.py)
            from .face import build_face_cache, load_face_cache
            self.face_cache = load_face_cache(cfg)
            if any(_stale(self.face_cache, k, p) for k, p, _, _ in items):
                self.face_cache = build_face_cache(cfg, items)
        raw_bank = [self._raw_steps(k, len(f)) for k, f in zip(bank["keys"], jepa_seqs)]
        stacked = np.concatenate([h[a] for h, a in zip(raw_bank, bank["seq_active"])])
        self.mean = stacked.mean(0)
        self.std = stacked.std(0) + 1e-3
        z = np.concatenate([(h - self.mean) / self.std for h in raw_bank])
        jn = np.median(np.linalg.norm(np.concatenate(jepa_seqs), axis=1))
        hn = np.median(np.linalg.norm(z, axis=1)) + 1e-6
        self.gain = cfg.hand_weight * jn / hn
        self.bank_steps = [self._scale(h) for h in raw_bank]

    def location_aug(self, offset: int, sigma: float) -> dict | None:
        """Where the body-relative location sits in the concatenated feature vector
        (``offset`` = width of the V-JEPA block), and how many feature units one shoulder
        width is after this featurizer's scaling. Used to shift the signing space of whole
        signs during training (location jitter), so a sign done higher or lower than in
        the dictionary is still recognised by its hand shape and movement."""
        if sigma <= 0:
            return None
        L0 = 60 + 5 + 3
        xs, ys, pres = [], [], []
        for k in range(2):
            b = k * PER_HAND + L0
            xs += [b, b + 2]                  # wrist x, index-tip x
            ys += [b + 1, b + 3]              # wrist y, index-tip y
            pres.append(k * PER_HAND + PER_HAND - 1)
        unit = self.gain / self.std
        thr = (0.5 - self.mean) * self.gain / self.std
        return {"x": [offset + i for i in xs], "y": [offset + i for i in ys],
                "unit_x": unit[xs].tolist(), "unit_y": unit[ys].tolist(),
                "present": [offset + i for i in pres], "present_thr": thr[pres].tolist(),
                "sigma": float(sigma)}

    def _scale(self, h: np.ndarray) -> np.ndarray:
        return ((h - self.mean) / self.std * self.gain).astype(np.float32)

    def _raw_steps(self, key: str, n_steps: int) -> np.ndarray:
        h = step_features(self.cache["videos"][key], n_steps, face=self.face, two=self.two, close=self.close)
        if self.expr:
            from .face import expr_step_features
            h = np.concatenate([h, expr_step_features(self.face_cache["videos"][key], n_steps)], 1)
        return h

    def for_video(self, path: str | Path, n_steps: int) -> np.ndarray:
        key = hand_key(path)
        if _stale(self.cache, key, path):
            self.cache = build_hands_cache(self.cfg, [Path(path)])
        if self.expr and _stale(self.face_cache, key, path):
            from .face import build_face_cache
            self.face_cache = build_face_cache(self.cfg, [Path(path)])
        return self._scale(self._raw_steps(key, n_steps))


class LocationJitter:
    """Shifts the body-relative hand location of one sign by a random (dx, dy), in
    shoulder widths, inside features that were further standardised by ``mean`` / ``std``
    (the downstream model's normalisation). Only steps where the hand is present move;
    shape and motion features are translation-invariant and stay as they are."""

    def __init__(self, aug: dict, mean: np.ndarray, std: np.ndarray):
        self.sigma = aug["sigma"]
        self.hands = []
        for k in range(2):
            xi, yi = aug["x"][2 * k:2 * k + 2], aug["y"][2 * k:2 * k + 2]
            p = aug["present"][k]
            self.hands.append((xi, yi, np.asarray(aug["unit_x"][2 * k:2 * k + 2]) / std[xi],
                               np.asarray(aug["unit_y"][2 * k:2 * k + 2]) / std[yi],
                               p, (aug["present_thr"][k] - mean[p]) / std[p]))

    def __call__(self, x: np.ndarray, rng) -> np.ndarray:
        dx, dy = rng.normal(0, self.sigma, 2)
        x = x.copy()
        for xi, yi, ux, uy, p, thr in self.hands:
            on = x[:, p] > thr
            if on.any():
                x[np.ix_(on, xi)] += (dx * ux).astype(x.dtype)
                x[np.ix_(on, yi)] += (dy * uy).astype(x.dtype)
        return x
