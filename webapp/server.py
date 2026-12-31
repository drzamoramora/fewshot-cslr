"""LESCO web demo: live camera and video-file recognition with the best trained run.

    python -m webapp [--run RUN_ID] [--port 8000]

* Live: the browser sends camera frames (JPEG, ~15 fps) over a WebSocket. The server runs
  MediaPipe hands + pose on each frame, the phrase detector with its motion gate
  (lesco/system/live.py), and the recogniser when a phrase ends. Sign mode returns the 3
  most similar dictionary signs; sentence mode returns the sequence of signs.
* Video file: an uploaded video (or a LESCO-Sentences sample) goes through the offline
  pipeline (same processing as training). The page plays it and shows each sign as the
  playback reaches it.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import struct
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from lesco.evaluation import compare, load_glosses
from lesco.features import list_sentence_videos, nfc
from lesco.system.features import square_landmarks
from lesco.system.live import PhraseDetector
from lesco.system.recognizer import SignRecognizer
from lesco.video import _decode_pyav

STATIC = Path(__file__).resolve().parent / "static"
MAX_UPLOAD_MB = 200

# telemetry off: a local demo needs no tracing, and it avoids OpenTelemetry version clashes
app = FastAPI(title="LESCO sign recognition", telemetry={"tracing": False, "metrics": False, "logs": False})
app.mount("/static", StaticFiles(directory=STATIC), name="static")
STATE: dict = {"rec": None}
RECOGNITION = ThreadPoolExecutor(1, thread_name_prefix="recognise")
SAMPLE_CACHE: dict[str, dict] = {}


def rec() -> SignRecognizer:
    if STATE["rec"] is None:
        raise HTTPException(503, "model not loaded")
    return STATE["rec"]


def load_model(run_dir: Path):
    STATE["rec"] = SignRecognizer(run_dir)


# ----------------------------------------------------------------- helpers
def _with_urls(cands: list[dict]) -> list[dict]:
    return [{**c, "example_url": f"/media/example/{c['example']}"} for c in cands]


def _decorate(result: dict) -> dict:
    for s in result.get("segments", []):
        s["candidates"] = _with_urls(s["candidates"])
    if "as_one_sign" in result:
        result["as_one_sign"]["candidates"] = _with_urls(result["as_one_sign"]["candidates"])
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


@app.get("/api/info")
def info():
    r = rec()
    return {**r.summary(), "signs": [{"label": l, "examples": r.examples[l]} for l in r.labels]}


@app.get("/api/samples")
def samples():
    return [{"name": n, "url": f"/media/sentence/{n}"} for n in _samples()]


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
def example(index: int):
    bank = rec().bank
    if not 0 <= index < len(bank["paths"]):
        raise HTTPException(404)
    path = _preview(Path(bank["paths"][index]), bank["spans"][index], bank["keys"][index])
    return FileResponse(path, media_type="video/mp4")


@app.get("/media/sentence/{name}")
def sentence_video(name: str):
    p = _samples().get(nfc(name))
    if p is None:
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    suffix = Path(file.filename or "video.mp4").suffix or ".mp4"
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 2**20:
        raise HTTPException(413, f"video larger than {MAX_UPLOAD_MB} MB")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        tmp = Path(f.name)
    try:
        res = await asyncio.get_running_loop().run_in_executor(RECOGNITION, rec().analyze_video, tmp)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"could not process the video: {exc}") from exc
    finally:
        tmp.unlink(missing_ok=True)
    return JSONResponse(_reference(file.filename or "", _decorate(res)))


@app.post("/api/analyze-sample/{name}")
async def analyze_sample(name: str):
    p = _samples().get(nfc(name))
    if p is None:
        raise HTTPException(404)
    if name not in SAMPLE_CACHE:
        res = await asyncio.get_running_loop().run_in_executor(RECOGNITION, rec().analyze_video, p)
        SAMPLE_CACHE[name] = _reference(p.name, _decorate(res))
    return JSONResponse(SAMPLE_CACHE[name])


# ------------------------------------------------------------------- live
class LiveSession:
    """MediaPipe + phrase detector for one browser connection."""

    def __init__(self, fps: float):
        from lesco.hands import HandExtractor
        self.hand_lm, self.pose_lm = HandExtractor()._landmarkers()
        self.detector = PhraseDetector(fps)
        self.last_ts = -1

    def close(self):
        self.hand_lm.close()
        self.pose_lm.close()

    def process(self, t_ms: float, jpeg: bytes):
        import mediapipe as mp
        from lesco.hands import _assign_sides
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            return None, None
        H, W = bgr.shape[:2]
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        ts = max(int(t_ms), self.last_ts + 1)
        self.last_ts = ts
        pose = np.full((33, 4), np.nan, np.float32)
        hands = np.full((2, 21, 3), np.nan, np.float32)
        pr = self.pose_lm.detect_for_video(img, ts)
        if pr.pose_landmarks:
            pose[:] = [(p.x, p.y, p.z, p.visibility) for p in pr.pose_landmarks[0]]
        hr = self.hand_lm.detect_for_video(img, ts)
        found = [np.array([(p.x, p.y, p.z) for p in lm], np.float32) for lm in hr.hand_landmarks]
        for slot, lm in _assign_sides(found, pose):
            hands[slot] = lm
        h, p = square_landmarks(hands, pose, W, H)
        phrase = self.detector.push(t_ms / 1000.0, h, p)
        d = self.detector
        line = None
        if not np.isnan(pose[11, 0]) and not np.isnan(pose[12, 0]):
            line = float((pose[11, 1] + pose[12, 1]) / 2 + d.rest_k * d.sw)   # y is in frame-height units
        msg = {"type": "frame", "status": d.status(), "rest_line": line,
               "shoulders": not (np.isnan(pose[11, 0]) or np.isnan(pose[12, 0])),
               "hands": [None if np.isnan(x[0, 0]) else np.round(x[:, :2], 4).tolist() for x in hands]}
        return msg, phrase


def recognise_phrase(phrase: dict) -> dict:
    r = rec()
    base = {"t0": phrase["t0"], "duration": phrase["duration"], "peak_speed": phrase["peak_speed"]}
    if not phrase["passed_gate"]:
        return {"type": "ignored", "reason": "no hand movement", **base}
    feats, times = r.features(phrase)
    if phrase["mode"] == "sign":
        from lesco.system.features import step_active
        res = r.search(feats, 3, step_active(phrase["active"]))
        return {"type": "sign", **base, "rejected": res["rejected"], "threshold": res["threshold"],
                "candidates": _with_urls(res["candidates"])}
    segs = r.transcribe_steps(feats, times)
    for s in segs:
        s["candidates"] = _with_urls(s["candidates"])
    return {"type": "sentence", **base, "segments": segs}


@app.websocket("/ws/live")
async def live(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_running_loop()
    mp_pool = ThreadPoolExecutor(1, thread_name_prefix="mediapipe")
    session = await loop.run_in_executor(mp_pool, LiveSession, rec().cfg.target_fps)
    send_lock = asyncio.Lock()

    async def send(msg):
        async with send_lock:
            await ws.send_text(json.dumps(msg, default=float))

    async def recognise(phrase):
        await send({"type": "processing"})
        try:
            out = await loop.run_in_executor(RECOGNITION, recognise_phrase, phrase)
        except Exception as exc:  # noqa: BLE001
            out = {"type": "error", "message": str(exc)}
        await send(out)

    await send({"type": "ready"})
    try:
        while True:
            m = await ws.receive()
            if m.get("type") == "websocket.disconnect":
                break
            if m.get("bytes"):
                b = m["bytes"]
                t_ms = struct.unpack("<d", b[:8])[0]
                msg, phrase = await loop.run_in_executor(mp_pool, session.process, t_ms, b[8:])
                if msg:
                    await send(msg)
                if phrase is not None:
                    asyncio.create_task(recognise(phrase))
            elif m.get("text"):
                c = json.loads(m["text"])
                if c.get("type") == "config":
                    d = session.detector
                    if c.get("mode") in ("sign", "sentence"):
                        d.mode = c["mode"]
                    if c.get("rest_k"):
                        d.rest_k = float(c["rest_k"])
                    d.reset()
    except WebSocketDisconnect:
        pass
    finally:
        await loop.run_in_executor(mp_pool, session.close)
        mp_pool.shutdown(wait=False)
