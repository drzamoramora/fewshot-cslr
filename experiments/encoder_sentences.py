"""E11: does a video encoder beat an image encoder on continuous signing?

The full sentence pipeline (BiLSTM segmenter + temporal verifier + DTW + rules, with the
MediaPipe hand channel) is trained and evaluated with V-JEPA 2.1 features and with
DINOv2 features, each with several training seeds. Only the visual features change:
the decoded frames, signer crop, step grid, active masks, hand cache, signer clusters
(V-JEPA appearance, label-free) and every hyper-parameter are identical.

Each encoder gets its own artifacts directory (artifacts/encoders/<name>/) whose
sign_bank.pt / sentence_features.pt hold that encoder's features; the current
artifacts/ models are not touched. The V-JEPA run retrains from scratch with the
same command as the current model (train --no-holdout), so both encoders are compared
under the same seeds.

Usage: .venv/bin/python experiments/encoder_sentences.py [--seeds 13 14 15] [--encoders vjepa dinov2]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.config import Config  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[13, 14, 15])
ap.add_argument("--encoders", nargs="+", default=["vjepa", "dinov2"],
                help="vjepa or a baseline name from artifacts/baselines (dinov2, dinov2_378, ...)")
ap.add_argument("--no-hands", action="store_true", help="visual features only (no MediaPipe channel)")
ap.add_argument("--face-zones", action="store_true", help="add the body-zone block to the hand channel")
ap.add_argument("--two-hand", action="store_true", help="add the two-hand relation block")
ap.add_argument("--closure", action="store_true", help="add the hand-closure block")
ap.add_argument("--face-expr", action="store_true", help="add the facial-expression block")
ap.add_argument("--no-visual", action="store_true",
                help="MediaPipe landmarks only: the encoder's features are dropped (use with --encoders vjepa)")
args = ap.parse_args()

cfg = Config()
A = cfg.artifacts_dir
base = A / "encoders"
PY = str(ROOT / ".venv" / "bin" / "python")


SUFFIX = ("_novisual" if args.no_visual else "") + ("_nohands" if args.no_hands else "") + ("_face" if args.face_zones else "") + ("_2h" if args.two_hand else "") + ("_close" if args.closure else "") + ("_expr" if args.face_expr else "")


def prepare(name: str) -> Path:
    d = base / (name + SUFFIX)
    d.mkdir(parents=True, exist_ok=True)
    hands = d / "hands.pt"
    if not hands.exists():
        os.symlink(A / "hands.pt", hands)
    if args.face_expr and not (d / "face.pt").exists():
        os.symlink(A / "face.pt", d / "face.pt")
    if name == "vjepa":
        for f in ("sign_bank.pt", "sentence_features.pt"):
            shutil.copy(A / f, d / f)
        return d
    bank = torch.load(A / "sign_bank.pt", weights_only=False)
    eb = torch.load(A / "baselines" / f"bank_{name}.pt", weights_only=False)
    assert list(eb["paths"]) == list(bank["paths"])
    bank["seq_feats"] = [f.astype(np.float16) for f in eb["seq_feats"]]
    # clip embedding = mean of the active steps (used only by the prototype tables)
    bank["clip_emb"] = np.stack([f[a].mean(0) if a.any() else f.mean(0)
                                 for f, a in zip(eb["seq_feats"], bank["seq_active"])]).astype(np.float32)
    # appearance (signer clustering) is kept from V-JEPA so the signer groups are identical
    torch.save(bank, d / "sign_bank.pt")
    sc = torch.load(A / "sentence_features.pt", weights_only=False)
    es = torch.load(A / "baselines" / f"sentences_{name}.pt", weights_only=False)["entries"]
    for k, e in sc["entries"].items():
        assert len(es[k]["feats"]) == len(e["feats"])
        e["feats"] = es[k]["feats"].astype(np.float16)
    torch.save(sc, d / "sentence_features.pt")
    return d


def run(cmd: list[str], log: Path):
    with open(log, "w") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        raise SystemExit(f"failed ({r.returncode}): {' '.join(cmd)} -> see {log}")


summary_path = base / "summary.json"
summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
for name in args.encoders:
    d = prepare(name)
    for seed in args.seeds:
        tag = f"{name}{SUFFIX} seed {seed}"
        g = ["--artifacts", str(d), "--seed", str(seed)] + (["--no-hands"] if args.no_hands else []) \
            + (["--face-zones"] if args.face_zones else []) + (["--two-hand"] if args.two_hand else []) + (["--closure"] if args.closure else []) \
            + (["--no-visual"] if args.no_visual else []) + (["--face-expr"] if args.face_expr else [])
        run([PY, "-m", "lesco", *g, "train", "--no-holdout"], d / f"train_seed{seed}.log")
        out = d / f"evaluation_seed{seed}.json"
        run([PY, "-m", "lesco", *g, "evaluate", "--json", str(out)], d / f"evaluation_seed{seed}.log")
        ev = json.loads(out.read_text())
        c = ev["transcription"]["confirmed"]
        summary[tag] = {"encoder": name + SUFFIX, "seed": seed, "hands": not args.no_hands, "isolated_temporal_top1": ev["isolated_temporal"]["top1"],
                        "probe_mean_rank": ev["probe"]["mean_rank"], "probe_recall@10": ev["probe"]["recall@10"],
                        **{k: c[k] for k in ("SER", "precision", "recall", "f1", "sign_acc", "sentence_acc")},
                        "per_sentence": [(s["video"], s["output"]) for s in ev["per_sentence"]]}
        summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False))
        print(f"{tag:26s} SER {c['SER']:.3f}  P {c['precision']:.3f}  R {c['recall']:.3f}  F1 {c['f1']:.3f}  "
              f"exact {c['sentence_acc']:.2f}   probe rank {ev['probe']['mean_rank']:.1f}", flush=True)
for name in args.encoders:
    name += SUFFIX
    rows = [v for v in summary.values() if v["encoder"] == name]
    m = {k: (np.mean([r[k] for r in rows]), np.std([r[k] for r in rows])) for k in ("SER", "f1", "sentence_acc")}
    print(f"{name:8s} mean over {len(rows)} seeds: SER {m['SER'][0]:.3f}±{m['SER'][1]:.3f}  "
          f"F1 {m['f1'][0]:.3f}±{m['f1'][1]:.3f}  exact {m['sentence_acc'][0]:.2f}±{m['sentence_acc'][1]:.2f}")
