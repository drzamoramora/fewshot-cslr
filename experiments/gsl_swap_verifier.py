"""Swap the temporal verifier of a trained GSL run, keeping its dictionary, featurizer and
segmenter (E25). Copies artifacts/gsl/<src>/ to artifacts/gsl/<src>_<arch>/, retrains only
sign_classifier.pt with the chosen network on the same dictionary, and sets
config.verifier_arch. Evaluate the new run with experiments/gsl_decode_sweep.py (SI dev).

Usage: .venv/bin/python experiments/gsl_swap_verifier.py curve_k10 spoter
"""
import json
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.system.features import Featurizer  # noqa: E402
from lesco.system.recognizer import config_from_dict  # noqa: E402
from lesco.temporal import train_temporal  # noqa: E402

src, arch = sys.argv[1], sys.argv[2]
torch.set_num_threads(8)
s_dir = ROOT / "artifacts" / "gsl" / src
d_dir = ROOT / "artifacts" / "gsl" / f"{src}_{arch}"
shutil.copytree(s_dir, d_dir, dirs_exist_ok=True,
                ignore=shutil.ignore_patterns("decode*.json", "sweep*.log", "eval_*.json", "log_*.txt"))
info = json.loads((d_dir / "run.json").read_text())
cfg = config_from_dict(info["config"])
bank = torch.load(d_dir / "bank.pt", map_location="cpu", weights_only=False)
fz = Featurizer.from_state(torch.load(d_dir / "featurizer.pt", map_location="cpu", weights_only=False))
seqs = [fz(x) for x in bank["raw"]]
t0 = time.time()
ck = train_temporal(seqs, bank["actives"], bank["labels"], cfg, arch=arch)
torch.save(ck, d_dir / "sign_classifier.pt")
info["config"]["verifier_arch"] = arch
info["id"] = d_dir.name
info["swapped_from"] = src
(d_dir / "run.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=float))
print(f"{d_dir.name}: {arch} verifier trained on {len(seqs)} examples in {time.time() - t0:.0f}s")
