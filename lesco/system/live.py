"""Live stream: phrase detection on per-frame landmarks, with a motion gate.

A phrase (one sign in ``sign`` mode, a sequence of signs in ``sentence`` mode) starts when
a hand is above the *rest line* (``rest_k`` shoulder widths below the shoulders) **and
moving**. It ends when the hands have been down for ``rest`` seconds, or have stayed up but
still for ``still`` seconds. Only phrases with real hand movement are recognised (the
motion gate), so hands resting on the chest or held in front of the camera do not produce
signs. Measured on the dictionary (RESEARCH_LOG E20):
  * the fastest hand of a real sign peaks at a median of 1.96 shoulder widths/s (1st
    percentile 0.27);
  * holds inside a sign last up to 0.8 s (99th percentile 0.6 s), so 1 s of stillness
    ends a phrase without cutting signs.

The recogniser's own rejection threshold (lesco/system/recognizer.py) then removes signs
that moved but match no dictionary sign well. The gate removes "not signing"; the
threshold removes "signing, but unsure".
"""
from __future__ import annotations

from collections import deque

import numpy as np

from .features import hand_speed

GATE = {
    "move_speed": 0.35,     # shoulder widths / s: a hand faster than this is moving
    "min_peak": 0.45,       # a phrase must reach this peak speed ...
    "min_moving_s": 0.2,    # ... and at least this much moving time (3 frames)
}
REST = {"sign": 1.2, "sentence": 3.0}        # seconds with the hands down that end a phrase
STILL = {"sign": 1.0, "sentence": 3.0}       # seconds with the hands up but still that end it
PRE_ROLL, POST_ROLL = 1.0, 0.6               # context kept around a phrase (seconds)
MAX_PHRASE = 20.0


def motion_gate(speed: np.ndarray, fps: float, gate: dict = GATE) -> bool:
    """True if a phrase with these per-frame hand speeds contains real movement."""
    if len(speed) == 0:
        return False
    return bool(speed.max() >= gate["min_peak"]
                and np.sum(speed > gate["move_speed"]) >= gate["min_moving_s"] * fps)


class PhraseDetector:
    """Feed one frame of landmarks at a time; returns a finished phrase when one ends."""

    def __init__(self, fps: float = 15.0, mode: str = "sign", rest_k: float = 2.0):
        self.fps, self.mode, self.rest_k = fps, mode, rest_k
        self.pre: deque = deque(maxlen=int(PRE_ROLL * 30))
        self.buf: list | None = None
        self.prev = None                     # previous frame's hands, for the speed
        self.sw = 0.3
        self.run = 0
        self.last_up = self.last_move = self.start = 0.0

    def reset(self):
        self.pre.clear()
        self.buf, self.prev, self.run = None, None, 0

    # ---------------------------------------------------------------- state
    def _line(self, pose):
        if np.isnan(pose[11, 0]) or np.isnan(pose[12, 0]):
            return None
        self.sw = 0.8 * self.sw + 0.2 * float(np.linalg.norm(pose[11, :2] - pose[12, :2]))
        return (pose[11, 1] + pose[12, 1]) / 2 + self.rest_k * self.sw

    def _speed(self, t, hands) -> float:
        if self.prev is None:
            return 0.0
        t0, h0 = self.prev
        dt = max(t - t0, 1e-3)
        pts = [0, 4, 8, 12, 16, 20]
        d = np.linalg.norm(hands[:, pts, :2] - h0[:, pts, :2], axis=-1).mean(1)   # per hand
        d = d[~np.isnan(d)]
        return float(d.max() / max(self.sw, 1e-3) / dt) if len(d) else 0.0

    def status(self) -> str:
        return "signing" if self.buf is not None else "idle"

    def push(self, t: float, hands: np.ndarray, pose: np.ndarray) -> dict | None:
        """``hands`` [2,21,3], ``pose`` [33,4] in square units (features.square_landmarks)."""
        line = self._line(pose)
        present = [h for h in hands if not np.isnan(h[0, 0])]
        up = bool(present) and (line is None or any(h[0, 1] < line for h in present))
        raw_speed = self._speed(t, hands)
        self.prev = (t, hands)
        moving = up and raw_speed > GATE["move_speed"]
        rec = {"t": t, "hands": hands, "pose": pose, "up": up, "moving": moving}
        self.run = self.run + 1 if moving else 0
        if self.buf is None:
            self.pre.append(rec)
            while self.pre and t - self.pre[0]["t"] > PRE_ROLL:
                self.pre.popleft()
            if self.run >= 2:
                self.buf = list(self.pre)
                self.start = self.last_up = self.last_move = t
            return None
        self.buf.append(rec)
        if up:
            self.last_up = t
        if moving:
            self.last_move = t
        if (t - self.last_up >= REST[self.mode] or t - self.last_move >= STILL[self.mode]
                or t - self.start >= MAX_PHRASE):
            return self._close()
        return None

    def _close(self) -> dict | None:
        buf, self.buf = self.buf, None
        end = self.last_move + POST_ROLL
        buf = [r for r in buf if r["t"] <= end]
        if len(buf) < 6:
            return None
        return phrase_from_frames(buf, self.fps, self.mode)


def phrase_from_frames(frames: list[dict], fps: float, mode: str) -> dict:
    """Resample a phrase to a uniform ``fps`` grid (nearest frame) and apply the gate."""
    t = np.array([r["t"] for r in frames])
    grid = np.arange(t[0], t[-1] + 1e-6, 1.0 / fps)
    idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    prev = np.clip(idx - 1, 0, len(t) - 1)
    idx = np.where(np.abs(t[prev] - grid) < np.abs(t[idx] - grid), prev, idx)
    hands = np.stack([frames[i]["hands"] for i in idx])
    pose = np.stack([frames[i]["pose"] for i in idx])
    moving = np.array([frames[i]["moving"] for i in idx])
    speed = hand_speed(hands, pose, fps)
    active = np.zeros(len(idx), bool)
    if moving.any():
        a, b = np.flatnonzero(moving)[[0, -1]]
        active[max(0, a - 2):b + 3] = True
    return {"hands": hands, "pose": pose, "times": (grid - grid[0]).astype(np.float32),
            "active": active, "mode": mode, "t0": float(t[0]), "duration": float(t[-1] - t[0]),
            "passed_gate": motion_gate(speed[active] if active.any() else speed, fps),
            "peak_speed": float(speed.max()) if len(speed) else 0.0}
