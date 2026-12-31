"""Frozen V-JEPA 2.1 video encoder producing clip embeddings and dense temporal features.

The checkpoint ``davevanveen/vjepa2.1-vitb-fpc64-384`` was converted with a development
version of ``transformers`` that supports V-JEPA 2.1. Released ``transformers`` versions
load it with the V-JEPA 2 code, which silently:

1. leaves ``encoder.layernorm`` randomly initialised (2.1 stores the trained final norm as
   ``encoder.distillation_norms.0``)  -> we copy it over;
2. ignores ``encoder.embeddings.video_mod_embed`` (modality embedding added to every video
   token)                                -> added with a forward hook (``use_mod_embed``);
3. uses non-interleaved RoPE while the config says ``use_rope_interleave: true``
                                         -> patched (``rope_interleave``).
"""
from __future__ import annotations

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoModel
from transformers.models.vjepa2 import modeling_vjepa2

from .video import uniform_indices

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)


def _rotate_interleaved(x, pos):
    """RoPE where sin/cos are repeated per (even, odd) pair — matches the pair rotation."""
    B, H, N, D = x.size()
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device) / (D / 2.0)
    omega = 1.0 / 10000 ** omega
    freq = pos.unsqueeze(-1) * omega
    emb_sin = freq.sin().repeat_interleave(2, dim=-1)
    emb_cos = freq.cos().repeat_interleave(2, dim=-1)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return x * emb_cos + y * emb_sin


_ORIGINAL_ROTATE = modeling_vjepa2.rotate_queries_or_keys


class JepaEncoder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.dtype = torch.float16 if cfg.fp16 and cfg.device != "cpu" else torch.float32

        modeling_vjepa2.rotate_queries_or_keys = (
            _rotate_interleaved if getattr(cfg, "rope_interleave", False) else _ORIGINAL_ROTATE)

        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()          # hide the UNEXPECTED-keys load report
        model = AutoModel.from_pretrained(cfg.model_id, ignore_mismatched_sizes=True)
        self._load_v21_extras(model)
        self.model = model.to(self.device, self.dtype).eval()

        mc = self.model.config
        self.tubelet = int(getattr(mc, "tubelet_size", 2))
        self.patch = int(getattr(mc, "patch_size", 16))
        self.hidden = int(mc.hidden_size)
        self.grid = cfg.resolution // self.patch

    # ------------------------------------------------------------------ setup
    def _load_v21_extras(self, model):
        path = hf_hub_download(self.cfg.model_id, "model.safetensors")
        with safe_open(path, "pt") as f:
            keys = set(f.keys())
            if "encoder.distillation_norms.0.weight" in keys:
                ln = model.encoder.layernorm
                ln.weight.data.copy_(f.get_tensor("encoder.distillation_norms.0.weight"))
                ln.bias.data.copy_(f.get_tensor("encoder.distillation_norms.0.bias"))
            if self.cfg.use_mod_embed and "encoder.embeddings.video_mod_embed" in keys:
                mod = torch.nn.Parameter(f.get_tensor("encoder.embeddings.video_mod_embed"),
                                         requires_grad=False)
                model.encoder.embeddings.register_parameter("video_mod_embed", mod)
                model.encoder.embeddings.register_forward_hook(
                    lambda m, inp, out: out + m.video_mod_embed.to(out.dtype))

    # --------------------------------------------------------------- forward
    def _to_tensor(self, clips: np.ndarray) -> torch.Tensor:
        """uint8 [B, T, H, W, 3] -> normalised float [B, T, 3, H, W] on device."""
        x = torch.from_numpy(clips).permute(0, 1, 4, 2, 3).float().div_(255.0)
        x = (x - _MEAN) / _STD
        return x.to(self.device, self.dtype)

    @torch.inference_mode()
    def tokens(self, clips: np.ndarray) -> torch.Tensor:
        """[B, T, H, W, 3] uint8 -> tokens [B, T/tubelet, H/16*W/16, D] (float32, CPU)."""
        B, T = clips.shape[:2]
        if T % self.tubelet:
            pad = self.tubelet - T % self.tubelet
            clips = np.concatenate([clips, np.repeat(clips[:, -1:], pad, axis=1)], axis=1)
            T += pad
        out = self.model(pixel_values_videos=self._to_tensor(clips), skip_predictor=True)
        h = out.last_hidden_state.float().cpu()
        return h.view(B, T // self.tubelet, -1, self.hidden)

    # --------------------------------------------------------------- pooling
    def _motion_topk(self, tok: torch.Tensor) -> torch.Tensor:
        """Indices of the patches that change the most over time (hands / arms).

        ``tok``: [T', P, D]. Mean-pooling *all* patches mostly encodes who is signing and
        where (clothes, background); restricting the pool to the moving patches keeps the
        hand shape / location / movement information that identifies the sign.
        """
        motion = (tok - tok.mean(0, keepdim=True)).norm(dim=-1).mean(0)   # [P]
        k = max(1, int(round(self.cfg.top_patch_frac * motion.numel())))
        return motion.topk(k).indices

    def clip_embedding(self, frames: np.ndarray, num_frames: int | None = None):
        """One vector for a whole (short) video.

        Returns (sign embedding [D] = mean of the moving patches over time,
                 appearance embedding [D] = mean of all tokens, used to identify the signer).
        """
        n = num_frames or self.cfg.clip_frames
        idx = uniform_indices(len(frames), n)
        tok = self.tokens(frames[idx][None])[0]          # [T', P, D]
        top = self._motion_topk(tok)
        return tok[:, top].mean(dim=(0, 1)).numpy(), tok.mean(dim=(0, 1)).numpy()

    def sequence_features(self, frames: np.ndarray, times: np.ndarray):
        """Dense features: one vector per tubelet (2 frames) over the whole video.

        The video is split into non-overlapping chunks of ``chunk_frames``; inside each
        chunk the moving patches are selected and averaged per time step. The last chunk
        is padded by repeating its final frame and the padded steps are discarded.
        Returns (feats [S, D] float32, step_times [S] seconds).
        """
        cf = self.cfg.chunk_frames
        T = len(frames)
        n_chunks = int(np.ceil(T / cf))
        padded = np.concatenate([frames, np.repeat(frames[-1:], n_chunks * cf - T, axis=0)])
        chunks = padded.reshape(n_chunks, cf, *frames.shape[1:])
        n_real = [min(cf, T - i * cf) for i in range(n_chunks)]
        feats = []
        for i in range(0, n_chunks, self.cfg.batch_size):
            tok = self.tokens(chunks[i:i + self.cfg.batch_size])  # [b, cf/2, P, D]
            for j, t in enumerate(tok):
                real = max(1, int(np.ceil(n_real[i + j] / self.tubelet)))
                top = self._motion_topk(t[:real])                  # ignore padded steps
                feats.append(t[:, top].mean(1))
        feats = torch.cat(feats).numpy()
        n_steps = int(np.ceil(T / self.tubelet))
        feats = feats[:n_steps]
        t_pad = np.concatenate([times, np.repeat(times[-1:], n_steps * self.tubelet - T)])
        step_times = t_pad.reshape(n_steps, self.tubelet)[:, 0]
        return feats.astype(np.float32), step_times.astype(np.float32)
