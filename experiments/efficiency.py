"""Efficiency of the deployed landmark system on CPU (paper table).

Per LESCO sentence video (all 20), wall-clock time of each stage:
  decode    read + crop + resample to 15 fps (lesco.video.read_video, as in extract_video)
  landmarks MediaPipe hands + pose (extract_video minus decode)
  features  landmark -> step features
  recognize segmenter + verifier + DTW + decoding (transcribe_steps)
With torch at 1 thread and at --threads N. Also: parameters and file sizes of each model, and
recognition time on GSL SI dev sentences (306 classes; landmarks from the cache) for a GSL run.

Run with the CPU otherwise idle.
Usage: .venv/bin/python experiments/efficiency.py [--run RUN_DIR] [--gsl-run artifacts/gsl/<tag>]
Output: artifacts/efficiency/results.json and a printed table.
"""
import argparse
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lesco.features import list_sentence_videos  # noqa: E402
from lesco.system.features import EXTRACT_SIZE, extract_video  # noqa: E402
from lesco.system.recognizer import SignRecognizer  # noqa: E402
from lesco.video import read_video  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default=None, help="LESCO run dir (default: runs/best.json)")
ap.add_argument("--gsl-run", default=None)
ap.add_argument("--gsl-sentences", type=int, default=100)
ap.add_argument("--threads", type=int, default=8)
args = ap.parse_args()

run = Path(args.run) if args.run else ROOT / "runs" / json.loads((ROOT / "runs" / "best.json").read_text())["run"]
out_dir = ROOT / "artifacts" / "efficiency"
out_dir.mkdir(parents=True, exist_ok=True)


def n_params(obj) -> int:
    if isinstance(obj, torch.nn.Module):
        return sum(p.numel() for p in obj.parameters())
    if isinstance(obj, (list, tuple)):
        return sum(n_params(o) for o in obj)
    if isinstance(obj, dict):
        return sum(n_params(o) for o in obj.values())
    return 0


def sizes(rec: SignRecognizer) -> dict:
    files = {p.name: p.stat().st_size for p in rec.run_dir.iterdir() if p.suffix in (".pt", ".json")}
    return {"segmenter_params": n_params(rec.models), "verifier_params": n_params(rec.temporal.model),
            "dictionary_examples": len(rec.bank["labels"]), "classes": len(rec.labels),
            "files_bytes": files, "total_bytes": sum(files.values())}


def lesco_timing(rec: SignRecognizer, videos: list[Path], threads: int) -> dict:
    torch.set_num_threads(threads)
    rows = []
    for v in videos:
        t0 = time.perf_counter()
        read_video(v, EXTRACT_SIZE, rec.cfg.resize_mode, rec.cfg.target_fps)
        t1 = time.perf_counter()
        lm = extract_video(v, rec.cfg)
        t2 = time.perf_counter()
        feats, times = rec.features(lm)
        t3 = time.perf_counter()
        rec.transcribe_steps(feats, times)
        t4 = time.perf_counter()
        dec = t1 - t0
        rows.append({"video": v.name, "duration": lm["duration"], "frames": len(lm["times"]), "decode": dec,
                     "landmarks": max(0.0, (t2 - t1) - dec), "features": t3 - t2, "recognize": t4 - t3})
    tot = {k: float(sum(r[k] for r in rows)) for k in ("duration", "frames", "decode", "landmarks", "features",
                                                        "recognize")}
    proc = tot["decode"] + tot["landmarks"] + tot["features"] + tot["recognize"]
    return {"threads": threads, "videos": len(rows), "rows": rows, "totals": tot,
            "ms_per_frame": {k: 1000 * tot[k] / tot["frames"] for k in ("decode", "landmarks", "features", "recognize")},
            "real_time_factor": proc / tot["duration"],
            "recognize_ms_per_video_second": 1000 * tot["recognize"] / tot["duration"]}


def gsl_timing(rec: SignRecognizer, n: int, threads: int) -> dict:
    torch.set_num_threads(threads)
    gsl = ROOT / "external" / "GSL"
    lines = (gsl / "meta" / "split" / "GSL_split" / "GSL_continuous" / "gsl_split_SI_dev.csv").read_text(
        encoding="utf-8").splitlines()[:n]
    cache, dur, t_feat, t_rec = {}, 0.0, 0.0, 0.0
    for line in lines:
        folder, sent = line.split("|")[0].split("/")[-2:]
        if folder not in cache:
            cache = {folder: dict(np.load(gsl / "landmarks" / f"{folder}.npz"))}
        z = cache[folder]
        lm = {"hands": z[f"{sent}/hands"].astype(np.float32), "pose": z[f"{sent}/pose"].astype(np.float32),
              "times": z[f"{sent}/times"]}
        dur += len(lm["times"]) / rec.cfg.target_fps
        t0 = time.perf_counter()
        feats, times = rec.features(lm)
        t1 = time.perf_counter()
        rec.transcribe_steps(feats, times)
        t2 = time.perf_counter()
        t_feat += t1 - t0
        t_rec += t2 - t1
    return {"threads": threads, "sentences": len(lines), "video_seconds": dur,
            "features_ms_per_video_second": 1000 * t_feat / dur, "recognize_ms_per_video_second": 1000 * t_rec / dur}


res = {"machine": {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
                   "torch": torch.__version__}}
rec = SignRecognizer(run)
videos = list_sentence_videos(rec.cfg.sentences_dir) if hasattr(rec.cfg, "sentences_dir") else \
    list_sentence_videos(ROOT / "LESCO-Sentences")
extract_video(videos[0], rec.cfg)                                       # warm-up (model loading)
res["lesco"] = {"run": run.name, "size": sizes(rec),
                "timing": [lesco_timing(rec, videos, t) for t in sorted({1, args.threads})]}
if args.gsl_run:
    g = SignRecognizer(ROOT / args.gsl_run)
    res["gsl"] = {"run": args.gsl_run, "size": sizes(g),
                  "timing": [gsl_timing(g, args.gsl_sentences, t) for t in sorted({1, args.threads})]}
(out_dir / "results.json").write_text(json.dumps(res, indent=1, default=float))

for name in ("lesco", "gsl"):
    if name not in res:
        continue
    s = res[name]["size"]
    print(f"{name}: {s['classes']} classes, {s['dictionary_examples']} examples; segmenter {s['segmenter_params']:,} "
          f"params, verifier {s['verifier_params']:,} params; files {s['total_bytes'] / 1e6:.1f} MB")
    for t in res[name]["timing"]:
        if name == "lesco":
            m = t["ms_per_frame"]
            print(f"  {t['threads']} thread(s): ms/frame decode {m['decode']:.1f}, landmarks {m['landmarks']:.1f}, "
                  f"features {m['features']:.2f}, recognize {m['recognize']:.2f}; real-time factor "
                  f"{t['real_time_factor']:.2f}; recognize {t['recognize_ms_per_video_second']:.0f} ms per video s")
        else:
            print(f"  {t['threads']} thread(s): features {t['features_ms_per_video_second']:.1f} ms, recognize "
                  f"{t['recognize_ms_per_video_second']:.0f} ms per video second ({t['sentences']} sentences)")
