"""Video decoding, resampling, resizing and motion analysis (OpenCV based)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# ImageNet mean in RGB uint8, used as padding colour so pads normalise to ~0.
_PAD_COLOR = (124, 116, 104)


@dataclass
class Video:
    path: Path
    frames: np.ndarray       # [T, S, S, 3] uint8 RGB, already resized
    times: np.ndarray        # [T] seconds of each kept frame
    src_fps: float
    duration: float
    box: tuple[int, int, int] | None = None   # signer crop in working-resolution pixels


def _resize(frame: np.ndarray, size: int, mode: str) -> np.ndarray:
    h, w = frame.shape[:2]
    if mode == "squash":
        return cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    if mode == "center":
        scale = size / min(h, w)
        nh, nw = max(size, round(h * scale)), max(size, round(w * scale))
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        y0, x0 = (nh - size) // 2, (nw - size) // 2
        return frame[y0:y0 + size, x0:x0 + size]
    if mode == "pad":
        scale = size / max(h, w)
        nh, nw = round(h * scale), round(w * scale)
        frame = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
        out = np.empty((size, size, 3), dtype=np.uint8)
        out[:] = _PAD_COLOR
        y0, x0 = (size - nh) // 2, (size - nw) // 2
        out[y0:y0 + nh, x0:x0 + nw] = frame
        return out
    raise ValueError(f"unknown resize mode: {mode}")


def signing_space_box(frames: list[np.ndarray], margin: float = 0.25,
                      min_side_frac: float = 0.6) -> tuple[int, int, int]:
    """Square (x0, y0, side) around where the signer moves (hands, arms, head).

    Normalises signer position *and* scale across recordings: the box follows the union
    of moving pixels, so a zoomed-in camera gives a proportionally larger box.
    """
    h, w = frames[0].shape[:2]
    sw = 160
    sh = max(1, round(h * sw / w))
    gray = np.stack([cv2.cvtColor(cv2.resize(f, (sw, sh), interpolation=cv2.INTER_AREA),
                                  cv2.COLOR_RGB2GRAY) for f in frames]).astype(np.int16)
    side_min = min_side_frac * min(h, w)
    if len(gray) < 2:
        side = min(h, w)
        return (w - side) // 2, (h - side) // 2, side
    acc = (np.abs(np.diff(gray, axis=0)) > 18).sum(0).astype(np.float32)
    ys, xs = np.nonzero(acc)
    if len(xs) < 20:
        side = min(h, w)
        return (w - side) // 2, (h - side) // 2, side
    wts = acc[ys, xs]

    def wq(v, q):
        o = np.argsort(v)
        c = np.cumsum(wts[o]) / wts.sum()
        return v[o][min(np.searchsorted(c, q), len(v) - 1)]

    x0, x1 = wq(xs, 0.01) * w / sw, (wq(xs, 0.99) + 1) * w / sw
    y0, y1 = wq(ys, 0.01) * h / sh, (wq(ys, 0.99) + 1) * h / sh
    side = max(x1 - x0, y1 - y0) * (1 + 2 * margin)
    side = int(max(side, side_min))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return int(cx - side / 2), int(cy - side / 2), side


def crop_square(frame: np.ndarray, box: tuple[int, int, int], size: int) -> np.ndarray:
    """Crop (x0, y0, side) — padding with the ImageNet mean outside the frame — and resize."""
    x0, y0, side = box
    h, w = frame.shape[:2]
    out = np.empty((side, side, 3), dtype=np.uint8)
    out[:] = _PAD_COLOR
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(w, x0 + side), min(h, y0 + side)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = frame[sy0:sy1, sx0:sx1]
    return cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def _iter_cv2(path: Path, start: float | None):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    if start:
        idx = int(start * fps)
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    try:
        while cap.grab():
            yield idx / fps, fps, cap
            idx += 1
    finally:
        cap.release()


def _decode_pyav(path: Path):
    """Error-tolerant fallback: skips corrupt h264 packets OpenCV gives up on."""
    import av
    frames, times = [], []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate or 30)
        for pkt in c.demux(s):
            try:
                for f in pkt.decode():
                    t = float(f.pts * s.time_base) if f.pts is not None else len(times) / fps
                    frames.append(f.to_ndarray(format="rgb24"))
                    times.append(t)
            except Exception:
                continue
    return frames, times, fps


def read_video(path: str | Path, size: int, mode: str = "pad",
               target_fps: float | None = 15.0,
               start: float | None = None, end: float | None = None,
               box: tuple[int, int, int] | None = None) -> Video:
    """Decode a video, resample it to ``target_fps`` and resize every frame to ``size``x``size``.

    ``start``/``end`` (seconds) optionally restrict decoding to a time window.
    """
    path = Path(path)
    if mode == "signer":   # keep frames at a working resolution, crop once the box is known
        work = 540

        def prep(f):
            hh, ww = f.shape[:2]
            return cv2.resize(f, (round(ww * work / hh), work), interpolation=cv2.INTER_AREA) \
                if hh > work else f
    else:
        def prep(f):
            return _resize(f, size, mode)
    step = 1.0 / target_fps if target_fps else 0.0
    lo = start or 0.0
    frames, times = [], []
    src_fps = 30.0
    next_t = lo
    for t, src_fps, cap in _iter_cv2(path, start):
        if end is not None and t > end:
            break
        if t + 1e-6 >= next_t:
            ok, bgr = cap.retrieve()
            if not ok:
                break
            frames.append(prep(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
            times.append(t)
            next_t = (next_t + step) if step else t

    if not frames:  # corrupt stream: tolerant decoding with PyAV
        raw, raw_t, src_fps = _decode_pyav(path)
        if raw_t:
            t0 = raw_t[0]
            raw_t = [t - t0 for t in raw_t]
        next_t = lo
        for f, t in zip(raw, raw_t):
            if t < lo - 1e-6:
                continue
            if end is not None and t > end:
                break
            if t + 1e-6 >= next_t:
                frames.append(prep(f))
                times.append(t)
                next_t = (next_t + step) if step else t

    if not frames:
        raise IOError(f"no frames decoded from {path}")
    if mode == "signer":
        if box is None:
            box = signing_space_box(frames)
        frames = [crop_square(f, box, size) for f in frames]
    duration = times[-1] + 1.0 / src_fps
    v = Video(path, np.stack(frames), np.asarray(times, dtype=np.float32), src_fps, duration)
    v.box = box
    return v


def uniform_indices(n_available: int, n_wanted: int) -> np.ndarray:
    return np.linspace(0, n_available - 1, n_wanted).round().astype(int)


def motion_energy(frames: np.ndarray, work_size: int = 96) -> np.ndarray:
    """Per-frame mean absolute grayscale difference with the previous frame."""
    small = np.stack([
        cv2.cvtColor(cv2.resize(f, (work_size, work_size), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_RGB2GRAY)
        for f in frames
    ]).astype(np.float32)
    diff = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2))
    energy = np.concatenate([[diff[0] if len(diff) else 0.0], diff])
    kernel = np.ones(3) / 3
    return np.convolve(energy, kernel, mode="same")


def active_mask(energy: np.ndarray, threshold: float = 0.25, pad: int = 1) -> np.ndarray:
    """Boolean mask of the contiguous span where the signer is moving.

    The rest pose at the start/end of an isolated sign video has low motion; everything
    between the first and last step above the threshold is considered the sign.
    """
    lo, hi = np.percentile(energy, 5), np.percentile(energy, 95)
    if hi - lo < 1e-6:
        return np.ones_like(energy, dtype=bool)
    above = np.where(energy > lo + threshold * (hi - lo))[0]
    mask = np.zeros_like(energy, dtype=bool)
    if len(above) == 0:
        mask[:] = True
        return mask
    s, e = max(0, above[0] - pad), min(len(energy), above[-1] + 1 + pad)
    mask[s:e] = True
    return mask
