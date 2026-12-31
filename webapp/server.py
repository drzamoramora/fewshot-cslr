"""Sign language web demo: video-file recognition with the best trained run.

    python -m webapp [--run RUN_ID] [--port 8000]

* Video file: an uploaded video (or a LESCO-Sentences sample) goes through the offline
  pipeline (same processing as training). The page plays it and shows each sign as the
  playback reaches it.
* Language: LESCO, and GSL when its run and data are present (webapp/gsl.py). The GSL
  samples are sentences of the unseen dev signer. Every API call takes ?lang=lesco|gsl
  (default lesco).
* Deployed mode (--assets DIR, e.g. a Hugging Face Space): the page data, sample results and
  videos are read from a snapshot exported by tools/build_space.py, so the datasets need not
  be present; the models still run on uploaded videos.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from lesco.evaluation import compare, load_glosses
from lesco.features import list_sentence_videos, nfc
from lesco.system.recognizer import SignRecognizer
from lesco.video import _decode_pyav

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_MB = 200

# telemetry off: a local demo needs no tracing, and it avoids OpenTelemetry version clashes
app = FastAPI(title="LESCO sign recognition", telemetry={"tracing": False, "metrics": False, "logs": False})
app.mount("/static", StaticFiles(directory=STATIC), name="static")
STATE: dict = {"rec": None, "gsl": None, "assets": None}
RECOGNITION = ThreadPoolExecutor(1, thread_name_prefix="recognise")
SAMPLE_CACHE: dict[tuple, dict] = {}
LANG = Query("lesco", pattern="^(lesco|gsl)$")


def rec() -> SignRecognizer:
    if STATE["rec"] is None:
        raise HTTPException(503, "model not loaded")
    return STATE["rec"]


def gsl():
    if STATE["gsl"] is None:
        raise HTTPException(404, "GSL is not loaded")
    return STATE["gsl"]


def rec_for(lang: str) -> SignRecognizer:
    return gsl().rec if lang == "gsl" else rec()


def load_model(run_dir: Path):
    STATE["rec"] = SignRecognizer(run_dir)


def load_gsl(run_dir: Path, upload_only: bool = False):
    from .gsl import GSLDemo, UploadOnly
    STATE["gsl"] = UploadOnly(run_dir) if upload_only else GSLDemo(run_dir)


def set_assets(path: Path):
    STATE["assets"] = Path(path)


def sample_key(name: str) -> str:
    """File name of a sample in the exported assets."""
    return hashlib.sha1(nfc(name).encode("utf-8")).hexdigest()[:16]


def _asset(lang: str, *parts: str) -> Path:
    p = STATE["assets"] / lang / Path(*parts)
    if not p.exists():
        raise HTTPException(404)
    return p


def _asset_json(lang: str, *parts: str):
    return json.loads(_asset(lang, *parts).read_text(encoding="utf-8"))


# ----------------------------------------------------------------- helpers
def _with_urls(cands: list[dict], lang: str = "lesco") -> list[dict]:
    return [{**c, "example_url": f"/media/example/{c['example']}?lang={lang}"} for c in cands]


def _decorate(result: dict, lang: str = "lesco") -> dict:
    for s in result.get("segments", []):
        s["candidates"] = _with_urls(s["candidates"], lang)
    if "as_one_sign" in result:
        result["as_one_sign"]["candidates"] = _with_urls(result["as_one_sign"]["candidates"], lang)
    return result


def _reference(name: str, result: dict) -> dict:
    ref = load_glosses(rec().cfg.glosses_file).get(nfc(name))
    if ref:
        result["reference"] = ref["glosses"]
        result["comparison"] = compare(ref["glosses"], result["glosses"])
    return result


def _samples() -> dict[str, Path]:
    return {nfc(p.name): p for p in list_sentence_videos(rec().cfg.sentences_dir)}


# ------------------------------------------------------------------ pages
@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/languages")
def languages():
    loaded = [l for l in ("lesco", "gsl") if STATE["rec" if l == "lesco" else "gsl"] is not None]
    if STATE["assets"]:
        return [l for l in loaded if (STATE["assets"] / l / "info.json").exists()]
    return loaded


@app.get("/api/info")
def info(lang: str = LANG):
    if STATE["assets"]:
        return _asset_json(lang, "info.json")
    if lang == "gsl":
        g = gsl()
        r, summ = g.rec, g.summary()
    else:
        r = rec()
        summ = r.summary()
    return {**summ, "lang": lang,
            "signs": [{"label": l, "examples": r.examples[l]} for l in r.labels]}


@app.get("/api/samples")
def samples(lang: str = LANG):
    if STATE["assets"]:
        return _asset_json(lang, "samples.json")
    if lang == "gsl":
        return gsl().sample_list()
    return [{"name": n, "title": n.removesuffix(".mp4")} for n in _samples()]


PREVIEW_HEIGHT = 360
PREVIEW_LOCK = threading.Lock()


def _frames(src: Path):
    """(time_s, BGR frame) of a video. 8 dictionary files have a corrupt h264 packet that
    OpenCV (and browsers) give up on; PyAV skips it, as in training (lesco/video.py)."""
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield i / fps, frame
        i += 1
    cap.release()
    if i:
        return
    raw, times, _ = _decode_pyav(src)
    t0 = times[0] if times else 0.0
    for f, t in zip(raw, times):
        yield t - t0, cv2.cvtColor(f, cv2.COLOR_RGB2BGR)


def _preview(src: Path, span: tuple, key: str) -> Path:
    """A small H.264 copy of a dictionary example (PREVIEW_HEIGHT px, only the sign's span),
    cached in artifacts/previews/. The originals are 1080p and 8 of them have a corrupt
    packet: in a page with dozens of them the browser runs out of video decoders or fails on
    the corrupt ones, and those show black."""
    s, e = span if span else (None, None)
    st = src.stat()
    tag = hashlib.sha1(f"{key}|{s}|{e}|{st.st_size}|{st.st_mtime_ns}|{PREVIEW_HEIGHT}".encode()).hexdigest()[:16]
    out = rec().cfg.artifacts_dir / "previews" / f"{tag}.mp4"
    if out.exists():
        return out
    with PREVIEW_LOCK:
        if out.exists():
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(src))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if not w or not h:
            return src
        size = (int(round(w * PREVIEW_HEIGHT / h / 2)) * 2, PREVIEW_HEIGHT)
        tmp = out.with_suffix(".tmp.mp4")
        writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"avc1"), fps, size)
        if not writer.isOpened():
            return src                          # no H.264 encoder: serve the original
        cap.release()
        n = 0
        for t, frame in _frames(src):
            if (s is not None and t < s) or (e is not None and t > e):
                continue
            writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
            n += 1
        writer.release()
        if not n:
            tmp.unlink(missing_ok=True)
            return src
        tmp.replace(out)
        return out


@app.get("/media/example/{index}")
def example(index: int, lang: str = LANG):
    if STATE["assets"]:
        return FileResponse(_asset(lang, "examples", f"{index}.mp4"), media_type="video/mp4")
    bank = rec_for(lang).bank
    if not 0 <= index < len(bank["paths"]):
        raise HTTPException(404)
    if lang == "gsl":
        return FileResponse(gsl().example_video(index), media_type="video/mp4")
    path = _preview(Path(bank["paths"][index]), bank["spans"][index], bank["keys"][index])
    return FileResponse(path, media_type="video/mp4")


@app.get("/media/sentence/{name:path}")
def sentence_video(name: str, lang: str = LANG):
    if STATE["assets"]:
        return FileResponse(_asset(lang, "sentences", f"{sample_key(name)}.mp4"), media_type="video/mp4")
    if lang == "gsl":
        if name not in gsl().samples:
            raise HTTPException(404)
        return FileResponse(gsl().sentence_video(name), media_type="video/mp4")
    p = _samples().get(nfc(name))
    if p is None:
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...), lang: str = LANG):
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 2**20:
        raise HTTPException(413, f"video larger than {MAX_UPLOAD_MB} MB")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        tmp = Path(f.name)
    try:
        res = await asyncio.get_running_loop().run_in_executor(RECOGNITION, rec_for(lang).analyze_video, tmp)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"could not process the video: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    res = _decorate(res, lang)
    return JSONResponse(res if lang == "gsl" else _reference(file.filename or "", res))


@app.post("/api/analyze-sample/{name:path}")
async def analyze_sample(name: str, lang: str = LANG):
    if STATE["assets"]:
        return JSONResponse(_asset_json(lang, "results", f"{sample_key(name)}.json"))
    loop = asyncio.get_running_loop()
    if (lang, name) in SAMPLE_CACHE:
        return JSONResponse(SAMPLE_CACHE[(lang, name)])
    if lang == "gsl":
        g = gsl()
        if name not in g.samples:
            raise HTTPException(404)
        res = _decorate(await loop.run_in_executor(RECOGNITION, g.analyze_sample, name), lang)
    else:
        p = _samples().get(nfc(name))
        if p is None:
            raise HTTPException(404)
        res = _reference(p.name, _decorate(await loop.run_in_executor(RECOGNITION, rec().analyze_video, p)))
    SAMPLE_CACHE[(lang, name)] = res
    return JSONResponse(res)
