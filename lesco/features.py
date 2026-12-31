"""Builds and caches V-JEPA features for the sign bank and the sentence videos."""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .config import LABEL_ALIASES, Config
from .video import active_mask, motion_energy, read_video

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def nfc(s: str) -> str:
    """macOS stores file names in NFD; normalise so 'árboles' compares equal everywhere."""
    return unicodedata.normalize("NFC", s)


def list_sign_videos(signs_dir: Path) -> list[tuple[str, Path]]:
    items = []
    for cls_dir in sorted(p for p in signs_dir.iterdir() if p.is_dir()):
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in VIDEO_EXT:
                label = nfc(cls_dir.name)
                items.append((LABEL_ALIASES.get(label, label), f))
    return items


def sign_key(path: str | Path, start: float | None = None, end: float | None = None) -> str:
    """'madre/madre_1.mp4', or 'madre/madre_1.mp4@0.83-end' for a part of a video."""
    p = Path(path)
    key = nfc(f"{p.parent.name}/{p.name}")
    if start is None and end is None:
        return key
    return f"{key}@{start or 0:.2f}-" + ("end" if end is None else f"{end:.2f}")


def file_stat(path: str | Path) -> list:
    st = Path(path).stat()
    return [st.st_size, int(st.st_mtime)]


def load_sign_segments(cfg: Config) -> dict:
    import json
    f = cfg.signs_segments_file
    if not f.exists():
        return {}
    raw = json.loads(f.read_text(encoding="utf-8"))
    return {nfc(k): v for k, v in raw.items() if not k.startswith("_")}


def list_sign_items(cfg: Config) -> list[tuple[str, Path, float | None, float | None, str]]:
    """(label, path, start, end, key) for every dictionary example, applying the
    multi-sign splits of ``data/sign_segments.json`` and the label aliases."""
    segs = load_sign_segments(cfg)
    items = []
    for label, path in list_sign_videos(cfg.signs_dir):
        parts = segs.get(sign_key(path))
        if not parts:
            items.append((label, path, None, None, sign_key(path)))
            continue
        for lab, start, end in parts:
            lab = LABEL_ALIASES.get(nfc(lab), nfc(lab))
            items.append((lab, path, start, end, sign_key(path, start, end)))
    return items


def list_sentence_videos(sentences_dir: Path) -> list[Path]:
    return sorted(f for f in sentences_dir.iterdir() if f.suffix.lower() in VIDEO_EXT)


def sentence_text(path: Path) -> tuple[str, str]:
    """'bomberos_Mi cocina está en fuego.mp4' -> ('bomberos', 'Mi cocina está en fuego')."""
    stem = nfc(path.stem)
    category, _, text = stem.partition("_")
    return (category, text.strip()) if text else ("", stem)


def step_mask_from_frames(frame_mask: np.ndarray, n_steps: int, tubelet: int) -> np.ndarray:
    pad = n_steps * tubelet - len(frame_mask)
    if pad > 0:
        frame_mask = np.concatenate([frame_mask, np.repeat(frame_mask[-1:], pad)])
    return frame_mask[: n_steps * tubelet].reshape(n_steps, tubelet).mean(1) >= 0.5


def _check_signature(obj: dict, cfg: Config, what: str):
    if obj.get("signature") != cfg.encoder_signature():
        raise RuntimeError(f"{what} was built with different encoder settings "
                           f"({obj.get('signature')}); rebuild it with the current config.")


# --------------------------------------------------------------------------- signs
def build_sign_bank(cfg: Config, encoder, log=print) -> dict:
    items = list_sign_items(cfg)
    # reuse already-encoded examples (same encoder settings, same video part)
    old = {}
    if cfg.sign_bank_path.exists():
        prev = torch.load(cfg.sign_bank_path, map_location="cpu", weights_only=False)
        if prev.get("signature") == cfg.encoder_signature():
            keys = prev.get("keys") or [sign_key(p) for p in prev["paths"]]
            stats = prev.get("stats") or [None] * len(keys)
            # an example is reused only if its video file is unchanged
            # (banks built before file stats were stored are fully re-encoded)
            old = {k: i for i, (k, p, st) in enumerate(zip(keys, prev["paths"], stats))
                   if st is not None and Path(p).exists() and st == file_stat(p)}
    n_new = sum(1 for it in items if it[4] not in old)
    log(f"Dictionary: {len(items)} examples from {cfg.signs_dir} ({n_new} to encode) ...")
    labels, paths, keys, clip_emb, appearance, seqs, times, actives = [], [], [], [], [], [], [], []
    spans, stats = [], []
    skipped = []
    for label, path, start, end, key in tqdm(items, unit="video"):
        if key in old:
            i = old[key]
            labels.append(label); paths.append(str(path)); keys.append(key)
            spans.append((start, end)); stats.append(file_stat(path))
            clip_emb.append(prev["clip_emb"][i]); appearance.append(prev["appearance"][i])
            seqs.append(prev["seq_feats"][i]); times.append(prev["seq_times"][i])
            actives.append(prev["seq_active"][i])
            continue
        if encoder is None:
            raise RuntimeError(f"{key} must be encoded: run `python -m lesco embed-signs`")
        try:
            video = read_video(path, cfg.resolution, cfg.resize_mode, cfg.target_fps, start=start, end=end)
        except IOError as exc:
            skipped.append(str(path))
            tqdm.write(f"[warning] skipping unreadable video: {exc}")
            continue
        emb, app = encoder.clip_embedding(video.frames)
        feats, t = encoder.sequence_features(video.frames, video.times)
        frame_active = active_mask(motion_energy(video.frames), cfg.motion_threshold, pad=2)
        act = step_mask_from_frames(frame_active, len(feats), encoder.tubelet)
        labels.append(label)
        paths.append(str(path))
        keys.append(key)
        spans.append((start, end))
        stats.append(file_stat(path))
        clip_emb.append(emb)
        appearance.append(app)
        seqs.append(feats.astype(np.float16))
        times.append(t)
        actives.append(act)
    bank = {
        "signature": cfg.encoder_signature(),
        "labels": labels,
        "paths": paths,
        "keys": keys,
        "spans": spans,
        "stats": stats,
        "segments": load_sign_segments(cfg),
        "clip_emb": np.stack(clip_emb).astype(np.float32),
        "appearance": np.stack(appearance).astype(np.float32),
        "seq_feats": seqs,
        "seq_times": times,
        "seq_active": actives,
        "skipped": skipped,
    }
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.save(bank, cfg.sign_bank_path)
    log(f"Saved sign bank -> {cfg.sign_bank_path}")
    return bank


def load_sign_bank(cfg: Config) -> dict:
    if not cfg.sign_bank_path.exists():
        raise FileNotFoundError("sign bank not found; run `python -m lesco embed-signs` first")
    bank = torch.load(cfg.sign_bank_path, map_location="cpu", weights_only=False)
    _check_signature(bank, cfg, "sign bank")
    if bank.get("segments", {}) != load_sign_segments(cfg):
        raise RuntimeError("data/sign_segments.json changed since the sign bank was built; "
                           "run `python -m lesco embed-signs` (only the changed videos are re-encoded)")
    bank.setdefault("keys", [sign_key(p) for p in bank["paths"]])
    bank.setdefault("spans", [(None, None)] * len(bank["paths"]))
    changed = [k for k, p, st in zip(bank["keys"], bank["paths"], bank.get("stats") or [None] * len(bank["keys"]))
               if st is not None and Path(p).exists() and st != file_stat(p)]
    if changed:
        raise RuntimeError(f"dictionary videos changed on disk ({', '.join(changed)}); "
                           "run `python -m lesco embed-signs`")
    bank["labels"] = [LABEL_ALIASES.get(l, l) for l in bank["labels"]]
    return bank


# ----------------------------------------------------------------------- sentences
def encode_sentence(cfg: Config, encoder, path: Path) -> dict:
    video = read_video(path, cfg.resolution, cfg.resize_mode, cfg.target_fps)
    feats, t = encoder.sequence_features(video.frames, video.times)
    _, app = encoder.clip_embedding(video.frames)
    category, text = sentence_text(path)
    return {"name": nfc(path.name), "path": str(path), "category": category, "text": text,
            "feats": feats.astype(np.float16), "times": t, "duration": video.duration,
            "appearance": app.astype(np.float32), "box": video.box}


def build_sentence_cache(cfg: Config, encoder, log=print) -> dict:
    paths = list_sentence_videos(cfg.sentences_dir)
    log(f"Encoding {len(paths)} sentence videos from {cfg.sentences_dir} ...")
    entries = {}
    for p in tqdm(paths, unit="video"):
        e = encode_sentence(cfg, encoder, p)
        entries[e["name"]] = e
    cache = {"signature": cfg.encoder_signature(), "entries": entries}
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cfg.sentence_cache_path)
    log(f"Saved sentence features -> {cfg.sentence_cache_path}")
    return cache


def load_sentence_cache(cfg: Config) -> dict | None:
    if not cfg.sentence_cache_path.exists():
        return None
    cache = torch.load(cfg.sentence_cache_path, map_location="cpu", weights_only=False)
    _check_signature(cache, cfg, "sentence cache")
    return cache
