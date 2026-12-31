"""Central configuration for the LESCO sign-to-text pipeline."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dictionary folders that are the same sign in LESCO. Their videos are relabelled as the
# target class when the sign bank is loaded, so the target gets more examples.
LABEL_ALIASES: dict[str, str] = {"agredir": "violento"}

# Lexical category used by the possessive rule. Set a priori from the meaning of each sign
# (not tuned on the sentences): signs a possessive can modify.
NOUN_CLASSES: frozenset[str] = frozenset({
    "arboles", "ataquecorazon", "basura", "calle", "carro", "casa", "cocina", "dolorestomago",
    "esposa", "esposo", "fosforo", "fuego", "hermana", "hijo", "llavecarro", "madre", "padre",
    "pistola", "tio", "vecino", "veneno"})
POSSESSIVES: frozenset[str] = frozenset({"mi"})


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Config:
    # --- data -------------------------------------------------------------
    signs_dir: Path = PROJECT_ROOT / "LESCO-Signs"
    sentences_dir: Path = PROJECT_ROOT / "LESCO-Sentences"
    glosses_file: Path = PROJECT_ROOT / "data" / "sentence_glosses.json"
    signs_segments_file: Path = PROJECT_ROOT / "data" / "sign_segments.json"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"

    # --- encoder (V-JEPA 2.1) ---------------------------------------------
    model_id: str = "davevanveen/vjepa2.1-vitb-fpc64-384"
    device: str = field(default_factory=default_device)
    fp16: bool = False
    resolution: int = 384          # model was pre-trained at 384x384
    resize_mode: str = "signer"    # signer (crop around signing space) | pad | center | squash
    target_fps: float = 15.0       # all videos are resampled to this rate
    clip_frames: int = 16          # frames for one isolated-sign "clip embedding"
    chunk_frames: int = 16         # frames per encoder pass for dense sequence features
    batch_size: int = 2            # chunks per forward pass
    use_mod_embed: bool = True     # add V-JEPA 2.1 video modality embedding if present
    rope_interleave: bool = True   # V-JEPA 2.1 config: use_rope_interleave
    top_patch_frac: float = 0.2    # fraction of most-moving patches pooled into a feature
    n_signers: int = 3             # signer clusters in the dictionary (for normalisation)
    sentence_norm: str = "signer"  # signer (dictionary cluster mean) | self (own temporal mean)

    # --- active-region detection (isolated sign videos) -------------------
    motion_threshold: float = 0.25  # fraction of (p95 - p5) motion range
    motion_pad_steps: int = 1

    # --- segmenter (BiLSTM) -----------------------------------------------
    hidden_size: int = 192
    num_layers: int = 2
    dropout: float = 0.3
    epochs: int = 40
    samples_per_epoch: int = 1500
    train_batch_size: int = 32
    lr: float = 1e-3
    min_signs: int = 2
    max_signs: int = 5
    blank_weight: float = 0.5
    seed: int = 13

    # --- decoding ---------------------------------------------------------
    smooth_steps: int = 3
    min_segment_steps: int = 3
    min_confidence: float = 0.4     # LSTM conf below this -> segment discarded
    confirm_threshold: float = 0.6  # LSTM conf at/above this -> confirmed, else "uncertain"
    merge_gap: float = 0.7          # seconds; same label closer than this is one sign
    blank_scale: float = 1.0        # blank probability multiplier before argmax (<1: more segments)
    w_lstm: float = 0.5             # fusion weights (normalised; DTW weight ignored if DTW off)
    w_proto: float = 0.25           # weight of the segment verifier (temporal or prototype)
    verifier: str = "temporal"      # "temporal" (sequence model) or "prototype" (mean vector)
    verifier_arch: str = "gru"      # temporal verifier network: "gru" (conv+BiGRU) or "spoter" (E25)
    realign_rounds: int = 0         # verifier-based re-alignment of the dictionary active spans (E28)
    realign_window: int = 3         # steps searched around the motion-mask span edges
    w_dtw: float = 0.25
    use_dtw: bool = True            # verify segments with subsequence DTW
    dtw_margin: float = 0.3         # seconds added around a segment for the DTW search
    dtw_must_agree: bool = False    # high-precision mode: confirm only if DTW picks the same sign
    use_duration_prior: bool = True # demote segments much shorter than the sign's typical length
    min_duration_frac: float = 0.4
    possessive_rule: bool = True    # LESCO grammar (CENAREC): Pro1.Pos precedes its noun, so a
                                    # confirmed MI not followed by a noun is demoted to uncertain
    confirm_by_agreement: bool = True  # confirm an uncertain segment if the verifier and DTW
                                       # both vote for its label
    ensemble: bool = False          # train one BiLSTM per held-out signer and average them

    # --- hand channel (MediaPipe) -----------------------------------------
    use_hands: bool = True          # append hand-shape features to the V-JEPA features
    use_visual: bool = True         # V-JEPA block; False = MediaPipe landmarks only (the V-JEPA
                                    # step grid is kept as a time grid, its features are dropped)
    hand_weight: float = 1.0        # norm of the hand block relative to the V-JEPA block
    face_zones: bool = False        # add body-zone features (hand vs forehead, eyes, nose, mouth,
                                    # chin, ears, neck, chest, abdomen) from the pose face points
    two_hand: bool = False          # add two-hand relation features (contact / grip between the
                                    # hands, relative position, thumb-index pinch)
    face_expr: bool = False         # add facial expression + head pose (MediaPipe Face Landmarker
                                    # blendshapes; lesco/face.py)
    closure: bool = False           # add hand-closure dynamics (opening/closing over time,
                                    # closing on contact, one-hand-moves asymmetry)
    loc_jitter: float = 0.0         # training only: random shift (shoulder widths) of the
                                    # signing space per sign, so location varies like across signers

    # ------------------------------------------------------------------------
    @property
    def sign_bank_path(self) -> Path:
        return self.artifacts_dir / "sign_bank.pt"

    @property
    def sentence_cache_path(self) -> Path:
        return self.artifacts_dir / "sentence_features.pt"

    @property
    def segmenter_path(self) -> Path:
        return self.artifacts_dir / "segmenter.pt"

    @property
    def temporal_path(self) -> Path:
        return self.artifacts_dir / "sign_classifier.pt"

    def encoder_signature(self) -> dict:
        """Settings that change the embeddings; caches built with other values are stale."""
        keys = ["model_id", "resolution", "resize_mode", "target_fps",
                "clip_frames", "chunk_frames", "use_mod_embed", "rope_interleave",
                "top_patch_frac"]
        return {k: getattr(self, k) for k in keys}

    def to_json(self) -> str:
        d = asdict(self)
        return json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in d.items()}, indent=2)
