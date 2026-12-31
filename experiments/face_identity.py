"""E19: does the facial-expression block describe the sign or the person?

1-nearest-neighbour on per-video summaries (mean and std of the 51 MediaPipe blendshapes;
hand features for reference) over the 117 dictionary videos: how often is the nearest
other video by the same signer cluster, and how often is it the same sign?
Usage: .venv/bin/python experiments/face_identity.py
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesco.config import Config  # noqa: E402
from lesco.hands import _interp_gaps, frame_features  # noqa: E402
from lesco.normalize import SignerNormalizer  # noqa: E402

cfg = Config()
bank = torch.load(cfg.sign_bank_path, weights_only=False)
signer = SignerNormalizer(bank, cfg.n_signers).assign
sign = np.array(bank["labels"])
F = torch.load(cfg.artifacts_dir / "face.pt", weights_only=False)["videos"]
H = torch.load(cfg.artifacts_dir / "hands.pt", weights_only=False)["videos"]


def nn(X, target):
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    D = ((X[:, None] - X[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    return float((target[D.argmin(1)] == target).mean())


def face(k, centred):
    b = _interp_gaps(F[k]["blend"])
    if np.all(np.isnan(b)):
        return np.zeros(102)
    if centred:                                   # expression change relative to the video's own face
        b = b - np.nanmedian(b, 0)
    b = np.nan_to_num(b)
    return np.concatenate([b.mean(0), b.std(0)])


print(f"chance: same signer {np.bincount(signer).max() / len(signer):.2f}, same sign {1 / len(set(sign)):.2f}")
for name, X in [("face blendshapes", np.stack([face(k, False) for k in bank["keys"]])),
                ("face, centred per video", np.stack([face(k, True) for k in bank["keys"]])),
                ("hands", np.stack([frame_features(H[k]).mean(0) for k in bank["keys"]]))]:
    print(f"{name:24s} nearest video: same signer {nn(X, signer):.2f}   same sign {nn(X, sign):.2f}")
