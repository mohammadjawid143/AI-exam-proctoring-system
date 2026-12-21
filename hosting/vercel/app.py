"""Hosted FastAPI entry point for the synthetic desk and on-device monitoring.

The browser cookie is disposable, untrusted simulation state, not authentication
or an evidence record. The API does not receive media. The separate live page processes media in the browser.
"""
import csv
import gzip
import hashlib
import io
import json
import re
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.request import Request as ModelRequest, urlopen
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

ROOT = Path(__file__).resolve().parent / "assets"
COOKIE = "exam_monitor_sample"
TTL = 3600
SID = re.compile(r"[a-f0-9]{32}")
app = FastAPI(title="Exam Monitor · Hosted FastAPI", version="1.0")
app.mount("/static", StaticFiles(directory=ROOT), name="static")
OBJECT_MODEL_LENGTH = 4_602_795
OBJECT_MODEL_SHA = "0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb"
OBJECT_MODEL_SOURCES = (
    "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite",
    "https://huggingface.co/litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0/resolve/2c3b3e2fc45b9fddf8ef8ad03a63ca874458add6/efficientdet_lite0_int8.tflite",
)


@lru_cache(maxsize=1)
def verified_object_model():
    # Fixed, public weights only; this endpoint never receives camera data.
    for url in OBJECT_MODEL_SOURCES:
        try:
            with urlopen(ModelRequest(url, headers={"User-Agent": "ExamMonitor/1.0"}), timeout=8) as response:
                data = response.read(OBJECT_MODEL_LENGTH + 1)
            if len(data) == OBJECT_MODEL_LENGTH and hashlib.sha256(data).hexdigest() == OBJECT_MODEL_SHA:
                return gzip.compress(data, compresslevel=5, mtime=0)
        except (OSError, ValueError):
            continue
    raise HTTPException(503, "Object model download unavailable")


@app.get("/models/objects-lite0-0720bf24.tflite", include_in_schema=False)
def object_weights():
    return Response(verified_object_model(), media_type="application/octet-stream", headers={
        "Content-Encoding": "gzip",
        "Cache-Control": "public, max-age=86400, immutable",
        "Vercel-CDN-Cache-Control": "public, s-maxage=604800",
    })


SAMPLES = [
    (3, "objects", "OBJECT_WARNING", "Simulated phone-like object in the workspace."),
    (6, "audio", "AUDIO_WARNING", "Simulated background sound above the demo threshold."),
    (9, "gaze", "GAZE_WARNING", "Simulated gaze outside the center of the screen."),
]


class Sample(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str = Field(pattern=r"^[a-f0-9]{32}$")
    start: int = Field(ge=0, le=4_102_444_799)
    end: int | None = Field(default=None, ge=0, le=4_102_444_799)


class Start(BaseModel):
    # The local dashboard sends the same form fields; only "demo" is used here.
    mode: Literal["demo"] = "demo"


def timestamp(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat()


def clock():
    return int(time.time())


def get_sessions(request, now):
    raw = request.cookies.get(COOKIE, "")
    if not raw or len(raw) > 1024:
        return []
    try:
        decoded = json.loads(raw)
        if not isinstance(decoded, list) or len(decoded) > 5:
            return []
        parsed = [Sample.model_validate(value) for value in decoded]
    except (ValueError, RecursionError, ValidationError):
        return []
    return [
        row for row in parsed
        if now - TTL <= row.start <= now and (row.end is None or row.start <= row.end <= now)
    ]


def save(request, response, rows):
    response.set_cookie(COOKIE, json.dumps([row.model_dump() for row in rows], separators=(",", ":")),
                        max_age=TTL, httponly=True, samesite="strict", secure=request.url.scheme == "https")


def selected(request, sid, now):
    if SID.fullmatch(sid):
        for row in get_sessions(request, now):
            if row.id == sid:
                return row
    raise HTTPException(404, "Demo session not found in this browser.")


def state(row, now):
    duration = (row.end if row.end is not None else now) - row.start
    flags = {category for after, category, _, _ in SAMPLES if duration >= after}
    signals = {category: {"state": "attention" if category in flags else "ready",
                          "label": "Sample flag" if category in flags else "Simulated"}
               for category in ("gaze", "objects", "audio")}
    for category in ("identity", "liveness"):
        signals[category] = {"state": "disabled", "label": "Not used"}
    return {"id": row.id, "mode": "demo", "exam_id": "DEMO-001", "student_id": "SAMPLE",
            "state": "finished" if row.end is not None else "live", "active": row.end is None,
            "started": timestamp(row.start), "live": {"frame": duration + 1, "signals": signals}}


def events(row, now):
    def event(at, category, code, severity, message):
        return {"time": timestamp(at), "category": category, "code": code,
                "severity": severity, "message": message, "image": None}
    end = now if row.end is None else row.end
    output = [event(row.start, "system", "SYSTEM_START", "info", "Hosted synthetic session started.")]
    output.extend(event(row.start + after, category, code, "warning", msg)
                  for after, category, code, msg in SAMPLES if row.start + after <= end)
    if row.end is not None:
        output.append(event(row.end, "system", "SYSTEM_END", "info", "Hosted synthetic session ended."))
    return output


@app.middleware("http")
async def policy(request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        # Same-origin app posts send a custom header and do not enable CORS.
        if request.headers.get("x-proctor-request") != "1" or (
                origin is not None and origin not in {f"https://{request.url.netloc}", f"http://{request.url.netloc}"}):
            return JSONResponse({"detail": "Use the hosted dashboard to control the sample."}, status_code=403)
    response = await call_next(request)
    if request.url.path != "/models/objects-lite0-0720bf24.tflite" or response.status_code != 200:
        response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    live = request.url.path in ("/", "/live")
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(self)" if live else "camera=(), microphone=()"
    response.headers["Referrer-Policy"] = "no-referrer"
    if live:
        # The legacy MediaPipe WASM bindings generate adapter functions at runtime.
        # Allow this only for the isolated, upload-free webcam document.
        cdn = "https://cdn.jsdelivr.net/npm/@mediapipe/face_mesh@0.4.1633559619/"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'none'; script-src 'self' 'unsafe-eval' {cdn}; "
            f"style-src 'self'; connect-src 'self' {cdn}; "
            "media-src 'self' blob:; worker-src 'self'; object-src 'none'; "
            "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
    elif request.url.path == "/static/object-worker.js":
        vision = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.22-rc.20250304/"
        response.headers["Content-Security-Policy"] = (
            f"default-src 'none'; script-src {vision} 'unsafe-eval'; "
            f"connect-src 'self' {vision} https://storage.googleapis.com/mediapipe-models/object_detector/ "
            "https://huggingface.co/litert-community/MediaPipe-ObjectDetector-EfficientDet-Lite0/ "
            "https://us.aws.cdn.hf.co https://eu.aws.cdn.hf.co https://cas-bridge.xethub.hf.co; object-src 'none'")
    elif request.url.path == "/static/identity-worker.js":
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src blob: 'wasm-unsafe-eval'; connect-src "
            "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/ "
            "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/; object-src 'none'")
    elif request.url.path not in ("/docs", "/redoc"):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
    return response


@app.get("/demo", include_in_schema=False)
@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "index.html")


@app.get("/", include_in_schema=False)
@app.get("/live", include_in_schema=False)
def live_preview():
    return FileResponse(ROOT / "live.html")


@app.get("/api/health")
def health():
    return {"status": "ok", "framework": "FastAPI", "scope": "hosted-synthetic"}


@app.get("/api/sessions")
def history(request: Request):
    now = clock()
    data = get_sessions(request, now)
    return {"sessions": [state(row, now) for row in data],
            "active": next((row.id for row in data if row.end is None), None)}


@app.post("/api/sessions", status_code=201)
def start(payload: Start, request: Request, response: Response):
    now = clock()
    data = get_sessions(request, now)
    if any(row.end is None for row in data):
        raise HTTPException(409, "End the active demo first.")
    row = Sample(id=uuid4().hex, start=now)
    save(request, response, [row, *data[:4]])
    return state(row, now)


@app.get("/api/sessions/{sid}")
def session(sid: str, request: Request):
    now = clock()
    return state(selected(request, sid, now), now)


@app.post("/api/sessions/{sid}/stop")
def stop(sid: str, request: Request, response: Response):
    now = clock()
    row = selected(request, sid, now)
    if row.end is None:
        row.end = now
        save(request, response, [row if old.id == sid else old for old in get_sessions(request, now)])
    return state(row, now)


@app.get("/api/sessions/{sid}/events")
def timeline(sid: str, request: Request):
    now = clock()
    return {"events": events(selected(request, sid, now), now)}


@app.get("/api/sessions/{sid}/export")
def report(sid: str, request: Request, format: Literal["csv", "json"] = "csv"):
    now = clock()
    row = selected(request, sid, now)
    records = events(row, now)
    headers = {"Content-Disposition": f'attachment; filename="DEMO-001-{sid[:8]}.{format}"'}
    if format == "json":
        return JSONResponse({"session": state(row, now), "events": records,
                             "notice": "Synthetic sample only. Flags are not findings of misconduct."},
                            headers=headers)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    keys = ("time", "code", "category", "severity", "message", "image")
    writer.writerow(("exam_id", "student_id", "mode", *keys))
    for event in records:
        writer.writerow(("DEMO-001", "SAMPLE", "demo", *(event[k] for k in keys)))
    return Response("\ufeff" + output.getvalue(), media_type="text/csv", headers=headers)
