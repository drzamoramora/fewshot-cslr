"""Build a self-contained Hugging Face Space (Docker) for the web demo.

The GSL frames (42 GB) and the original LESCO videos cannot go into a Space, so this script
exports a snapshot of everything the demo page shows, made with the local data:
  * page data: model info and sample lists (info.json, samples.json);
  * the recognition result of every sample sentence (results/<key>.json), computed exactly as
    the local demo computes it;
  * small H.264 videos: the sample sentences (sentences/<key>.mp4) and every dictionary
    example (examples/<index>.mp4), so any candidate shown in a result has its video.
Two kinds of output:
  * Docker (default): the Space runs `python -m webapp --assets demo_assets`; it serves the
    snapshot and still runs the real models on videos uploaded by visitors. Docker Spaces
    need a paid Hugging Face plan.
  * --static: a plain website (free static Space, or any static host such as GitHub Pages):
    the page reads the snapshot directly; uploading a video is hidden, because it needs
    the models (run the demo locally for that).

Usage (needs the local LESCO data, and for GSL the GSL run and external/GSL):
  .venv/bin/python tools/build_space.py --out deploy/hf-space
  .venv/bin/python tools/build_space.py --static --out deploy/hf-static
  .venv/bin/hf upload <user>/<space> deploy/hf-static . --repo-type space
"""
import argparse
import asyncio
import json
import shutil
import sys
import time
from pathlib import Path

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DOCKERFILE = """\
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libegl1 libgles2 \\
    && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
COPY --chown=user . .
USER user
ENV GLOG_minloglevel=2 TF_CPP_MIN_LOG_LEVEL=3 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
EXPOSE 7860
CMD ["python", "-m", "webapp", "--assets", "demo_assets", "--gsl-run", "gsl_run", "--host", "0.0.0.0", "--port", "7860"]
"""

REQUIREMENTS = """\
torch==2.15.0
numpy==2.5.5
scikit-learn==1.9.1
scipy==1.18.1
opencv-python-headless==5.1.0.95
av==19.0.2
mediapipe==1.2.3
tqdm==4.70.1
fastapi==0.165.1
uvicorn==0.55.0
python-multipart==0.0.34
"""

SPACE_README = """\
---
title: Few-Shot Sign Language Recognition
emoji: ✋
colorFrom: blue
colorTo: green
{sdk}
pinned: false
license: mit
short_description: Sign recognition from a small dictionary (LESCO and GSL)
---

# Few-shot continuous sign language recognition from a small dictionary

Demo of a lightweight method that recognizes signed sentences after seeing only a few videos
of each sign. It was developed on Costa Rican Sign Language (LESCO) and tested, without
changes, on Greek Sign Language (GSL). Everything runs on CPU.

- **Video file**: pick a sample sentence{upload}. The page shows each recognized sign when
  playback reaches it, with alternatives and a dictionary example of each sign.
- **Dictionary**: every sign the model knows.

The GSL samples are sentences of a signer the model never saw in training (the
signer-independent development split).

Code, paper reproduction and details: https://github.com/drzamoramora/fewshot-cslr

Data: LESCO, Zenodo doi:10.5281/zenodo.6345338. GSL, Adaloglou et al., IEEE Trans. Multimedia,
2022 (https://vcl.iti.gr/dataset/gsl/), CC BY 4.0; the videos shown here are resized excerpts.

© 2026 Dr. Juan Zamora-Mora. Code released under the MIT License.
"""


def transcode(src: Path, dst: Path, height: int, crf: int) -> None:
    """H.264 (yuv420p, faststart) copy of a video at the given height."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.mp4")
    with av.open(str(src)) as inp, av.open(str(tmp), "w", options={"movflags": "faststart"}) as out:
        vs = inp.streams.video[0]
        rate = vs.average_rate or 30
        st = None
        for frame in inp.decode(vs):
            if st is None:
                w = int(round(frame.width * height / frame.height / 2)) * 2
                st = out.add_stream("libx264", rate=rate)
                st.width, st.height, st.pix_fmt = w, height, "yuv420p"
                st.options = {"crf": str(crf), "preset": "slow"}
            for p in st.encode(frame.reformat(width=st.width, height=st.height, format="yuv420p")):
                out.mux(p)
        if st is not None:
            for p in st.encode():
                out.mux(p)
    tmp.replace(dst)


def export_lang(server, lang: str, out: Path, ex_h: int, sent_h: int) -> None:
    d = out / "demo_assets" / lang
    info = server.info(lang)
    (d).mkdir(parents=True, exist_ok=True)
    (d / "info.json").write_text(json.dumps(info, ensure_ascii=False, default=float), encoding="utf-8")
    samples = [{**s, "key": server.sample_key(s["name"])} for s in server.samples(lang)]
    (d / "samples.json").write_text(json.dumps(samples, ensure_ascii=False), encoding="utf-8")
    t0 = time.time()
    for s in samples:
        name, key = s["name"], server.sample_key(s["name"])
        res = asyncio.run(server.analyze_sample(name, lang))
        (d / "results" / f"{key}.json").parent.mkdir(parents=True, exist_ok=True)
        (d / "results" / f"{key}.json").write_bytes(res.body)
        dst = d / "sentences" / f"{key}.mp4"
        if not dst.exists():
            transcode(Path(server.sentence_video(name, lang).path), dst, sent_h, 26)
    print(f"[{lang}] {len(samples)} samples in {time.time() - t0:.0f}s", flush=True)
    n = len(server.rec_for(lang).bank["paths"])
    t0 = time.time()
    for i in range(n):
        dst = d / "examples" / f"{i}.mp4"
        if not dst.exists():
            transcode(Path(server.example(i, lang).path), dst, ex_h, 30)
        if (i + 1) % 250 == 0:
            print(f"[{lang}] examples {i + 1}/{n} ({time.time() - t0:.0f}s)", flush=True)
    print(f"[{lang}] {n} examples done", flush=True)


def copy_code(out: Path, lesco_run: Path, gsl_run: Path | None) -> None:
    ign = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")
    for sub in ("lesco", "webapp"):
        shutil.rmtree(out / sub, ignore_errors=True)
        shutil.copytree(ROOT / sub, out / sub, ignore=ign)
    (out / "models").mkdir(exist_ok=True)
    for f in ("hand_landmarker.task", "pose_landmarker_lite.task"):
        shutil.copy2(ROOT / "models" / f, out / "models" / f)
    (out / "data").mkdir(exist_ok=True)
    for f in (ROOT / "data").glob("*.json"):
        shutil.copy2(f, out / "data" / f.name)
    model_files = ("run.json", "bank.pt", "featurizer.pt", "segmenter.pt", "sign_classifier.pt")
    dst = out / "runs" / lesco_run.name
    dst.mkdir(parents=True, exist_ok=True)
    for f in model_files:
        shutil.copy2(lesco_run / f, dst / f)
    shutil.copy2(ROOT / "runs" / "best.json", out / "runs" / "best.json")
    if gsl_run is not None:
        (out / "gsl_run").mkdir(exist_ok=True)
        for f in model_files + ("cuts.json",):
            shutil.copy2(gsl_run / f, out / "gsl_run" / f)
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE")
    (out / "Dockerfile").write_text(DOCKERFILE)
    (out / "requirements.txt").write_text(REQUIREMENTS)
    (out / "README.md").write_text(SPACE_README.format(sdk="sdk: docker\napp_port: 7860",
                                                       upload=" or upload a video"), encoding="utf-8")
    (out / ".gitattributes").write_text("*.mp4 filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.pt filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.task filter=lfs diff=lfs merge=lfs -text\n")


def write_static_site(out: Path) -> None:
    """index.html + static/ for a server-less site that reads demo_assets/ directly."""
    src = ROOT / "webapp" / "static"
    (out / "static").mkdir(parents=True, exist_ok=True)
    for f in ("app.js", "style.css"):
        shutil.copy2(src / f, out / "static" / f)
    html = (src / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/', 'href="static/').replace('src="/static/', 'src="static/')
    html = html.replace('<script src="static/', '<script>window.STATIC_DEMO = true;</script>\n<script src="static/', 1)
    assert "window.STATIC_DEMO" in html
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "README.md").write_text(SPACE_README.format(sdk="sdk: static\napp_file: index.html", upload=""),
                                   encoding="utf-8")
    shutil.copy2(ROOT / "LICENSE", out / "LICENSE")
    (out / ".gitattributes").write_text("*.mp4 filter=lfs diff=lfs merge=lfs -text\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "deploy" / "hf-space"))
    ap.add_argument("--no-gsl", action="store_true")
    ap.add_argument("--static", action="store_true", help="server-less website instead of a Docker Space")
    ap.add_argument("--gsl-run", default=None)
    ap.add_argument("--example-height", type=int, default=240)
    ap.add_argument("--sentence-height", type=int, default=360)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from lesco.system.__main__ import _run_dir
    from webapp import gsl, server

    lesco_run = _run_dir(None)
    server.load_model(lesco_run)
    gsl_run = None
    if not a.no_gsl:
        gsl_run = Path(a.gsl_run) if a.gsl_run else gsl.DEFAULT_RUN
        if not gsl.available(gsl_run):
            sys.exit("GSL run or data not found (use --no-gsl)")
        server.load_gsl(gsl_run)
    if a.static:
        write_static_site(out)
    else:
        copy_code(out, lesco_run, gsl_run)
    langs = ["lesco"] + (["gsl"] if gsl_run is not None else [])
    for lang in langs:
        export_lang(server, lang, out, a.example_height, a.sentence_height)
    (out / "demo_assets" / "languages.json").write_text(json.dumps(langs))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"Space folder ready: {out} ({size / 2**20:.0f} MB)")


if __name__ == "__main__":
    main()
