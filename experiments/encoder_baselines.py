"""Dictionary features from other frozen self-supervised encoders, for the E8 comparison.

Same input and pooling as V-JEPA 2.1 so that only the encoder changes:
  * same decoded frames (15 fps, signer crop, same video part as the sign bank);
  * chunks of 16 frames, one step per 2 frames (V-JEPA's tubelet), so the step grid and the
    active-step masks of the sign bank apply unchanged;
  * per chunk, the 20 % most-moving patches are averaged per step;
  * appearance = mean of all tokens (not used: the V-JEPA signer clusters are reused, so
    signer normalisation is identical for every encoder).

Encoders (frozen, no fine-tuning, native resolution 224):
  videomae  MCG-NJU/videomae-base  video, self-supervised (masked autoencoding, Kinetics-400)
  dinov2    facebook/dinov2-base   image, self-supervised, applied per frame

Output: artifacts/baselines/bank_<name>.pt with seq_feats (list of [S, D]) aligned to
sign_bank.pt, and with --sentences also artifacts/baselines/sentences_<name>.pt aligned to
sentence_features.pt (same signer crop box per sentence).
Usage: .venv/bin/python experiments/encoder_baselines.py [--sentences] [--res=378] videomae dinov2
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lesco.config import Config  # noqa: E402
from lesco.features import load_sign_bank  # noqa: E402
from lesco.video import read_video  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
CHUNK, TUBELET, RES = 16, 2, 224
for _a in sys.argv[1:]:                 # --res=378: input resolution (DINOv2 only; VideoMAE is fixed at 224)
    if _a.startswith("--res="):
        RES = int(_a.split("=")[1])

cfg = Config()
dev = cfg.device


def to_tensor(frames: np.ndarray) -> torch.Tensor:
    """uint8 [T, H, W, 3] at 384 -> normalised float [T, 3, 224, 224]."""
    small = np.stack([cv2.resize(f, (RES, RES), interpolation=cv2.INTER_AREA) for f in frames])
    x = torch.from_numpy(small).permute(0, 3, 1, 2).float().div_(255.0)
    return (x - MEAN) / STD


class VideoMAE:
    def __init__(self):
        from transformers import VideoMAEModel
        self.m = VideoMAEModel.from_pretrained("MCG-NJU/videomae-base").to(dev).eval()

    @torch.inference_mode()
    def chunk_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """[16, 3, H, W] -> [8 steps, 196 patches, 768]."""
        h = self.m(pixel_values=x[None].to(dev)).last_hidden_state[0].float().cpu()
        return h.view(CHUNK // TUBELET, -1, h.shape[-1])


class DINOv2:
    def __init__(self):
        from transformers import Dinov2Model
        self.m = Dinov2Model.from_pretrained("facebook/dinov2-base").to(dev).eval()

    @torch.inference_mode()
    def chunk_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """[16, 3, H, W] -> per-frame patch tokens averaged over each pair of frames: [8, 256, 768]."""
        h = self.m(pixel_values=x.to(dev)).last_hidden_state[:, 1:].float().cpu()   # drop CLS
        return h.view(CHUNK // TUBELET, TUBELET, *h.shape[1:]).mean(1)


ENCODERS = {"videomae": VideoMAE, "dinov2": DINOv2}
SUFFIX = "" if RES == 224 else f"_{RES}"     # e.g. bank_dinov2_378.pt


def sequence_features(enc, frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = len(frames)
    n_chunks = int(np.ceil(T / CHUNK))
    padded = np.concatenate([frames, np.repeat(frames[-1:], n_chunks * CHUNK - T, axis=0)])
    feats, app = [], []
    for i in range(n_chunks):
        tok = enc.chunk_tokens(to_tensor(padded[i * CHUNK:(i + 1) * CHUNK]))
        real = max(1, int(np.ceil(min(CHUNK, T - i * CHUNK) / TUBELET)))
        t = tok[:real]
        motion = (t - t.mean(0, keepdim=True)).norm(dim=-1).mean(0)
        top = motion.topk(max(1, int(round(cfg.top_patch_frac * motion.numel())))).indices
        feats.append(tok[:, top].mean(1))
        app.append(t.mean((0, 1)))
    feats = torch.cat(feats).numpy()[:int(np.ceil(T / TUBELET))]
    return feats.astype(np.float32), torch.stack(app).mean(0).numpy()


bank = load_sign_bank(cfg)
do_sentences = "--sentences" in sys.argv
names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(ENCODERS)
out_dir = cfg.artifacts_dir / "baselines"
out_dir.mkdir(parents=True, exist_ok=True)
for name in names:
    t0 = time.time()
    enc = ENCODERS[name]()
    seqs, apps = [], []
    for k, (path, (start, end)) in enumerate(zip(bank["paths"], bank["spans"])):
        v = read_video(path, cfg.resolution, cfg.resize_mode, cfg.target_fps, start=start, end=end)
        f, a = sequence_features(enc, v.frames)
        n_ref = len(bank["seq_feats"][k])
        if len(f) != n_ref:                       # keep the bank's step grid exactly
            f = f[:n_ref] if len(f) > n_ref else np.concatenate([f, np.repeat(f[-1:], n_ref - len(f), 0)])
        seqs.append(f)
        apps.append(a)
    torch.save({"encoder": name, "paths": bank["paths"], "seq_feats": seqs, "appearance": np.stack(apps)},
               out_dir / f"bank_{name}{SUFFIX}.pt")
    print(f"{name}: {len(seqs)} videos, dim {seqs[0].shape[1]}, {time.time() - t0:.0f}s", flush=True)
    if do_sentences:
        from lesco.features import load_sentence_cache
        sc = load_sentence_cache(cfg)
        ents = {}
        for key, e in sc["entries"].items():
            v = read_video(e["path"], cfg.resolution, cfg.resize_mode, cfg.target_fps, box=e["box"])
            f, a = sequence_features(enc, v.frames)
            n_ref = len(e["feats"])
            if len(f) != n_ref:
                f = f[:n_ref] if len(f) > n_ref else np.concatenate([f, np.repeat(f[-1:], n_ref - len(f), 0)])
            ents[key] = {"feats": f, "appearance": a}
        torch.save({"encoder": name, "entries": ents}, out_dir / f"sentences_{name}{SUFFIX}.pt")
        print(f"{name}: {len(ents)} sentences, {time.time() - t0:.0f}s", flush=True)
    del enc
