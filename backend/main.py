"""Private, single-workstation exam monitoring and human review."""
import atexit
import csv
import io
import ipaddress
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.runtime import BASE, ID, IMAGE, ROOT, SID, event_rows, load, now, save

STATIC = Path(__file__).parent / "static"


class StartRequest(BaseModel):
    mode: Literal["demo", "camera"] = "demo"
    exam_id: str = Field("DEMO-001", min_length=1, max_length=40)
    student_id: str = Field("CANDIDATE-01", min_length=1, max_length=40)
    camera_index: int = Field(0, ge=0, le=8)
    consent: bool = False
    evidence: bool = False
    gaze: bool = True
    objects: bool = True
    identity: bool = False
    framing: bool = False
    liveness: bool = False
    audio: bool = False


class Supervisor:
    def __init__(self, root):
        self.root = root
        self.lock = threading.RLock()
        self.proc = None
        self.current = None

    def folder(self, sid):
        folder = self.root / sid
        if not SID.fullmatch(sid) or folder.is_symlink() or not (folder / "session.json").is_file():
            raise HTTPException(404, "Session not found.")
        return folder

    def _reap(self):
        if self.proc is None or self.proc.poll() is None:
            return
        folder = self.root / self.current
        if self.proc.stdin:
            self.proc.stdin.close()
        if not (folder / "outcome.json").exists():
            save(folder / "outcome.json", {"state": "failed", "ended": now(),
                 "error": f"Capture process exited without a report (code {self.proc.returncode})."})
        (folder / "preview.jpg").unlink(missing_ok=True)
        self.proc = self.current = None

    def start(self, request):
        with self.lock:
            self._reap()
            if self.proc is not None:
                raise HTTPException(409, "Stop the current session before starting another.")
            if not all(ID.fullmatch(value) for value in (request.exam_id, request.student_id)):
                raise HTTPException(422, "Use 1–40 letters, digits, underscores or hyphens, starting with a letter or digit.")
            if request.mode == "camera" and not request.consent:
                raise HTTPException(422, "Confirm that the participant was informed and agreed to monitoring.")
            sid = uuid4().hex
            self.root.mkdir(parents=True, exist_ok=True)
            folder = self.root / sid
            folder.mkdir(mode=0o700)
            config = request.model_dump(exclude={"consent"})
            if request.mode == "demo":
                config["evidence"] = False
            save(folder / "session.json", {**config, "id": sid, "started": now()})
            try:
                with (folder / "worker.log").open("wb") as output:
                    self.proc = subprocess.Popen(
                        [sys.executable, "-m", "backend.worker", str(folder.resolve())],
                        cwd=BASE, stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT,
                    )
            except OSError as exc:
                save(folder / "outcome.json", {"state": "failed", "ended": now(),
                                               "error": "The capture worker could not start."})
                raise HTTPException(503, "The capture worker could not start.") from exc
            self.current = sid
            return self.status(sid)

    def status(self, sid):
        with self.lock:
            self._reap()
            folder = self.folder(sid)
            config = load(folder / "session.json")
            active = sid == self.current
            live = load(folder / "live.json") if (folder / "live.json").exists() else None
            outcome = load(folder / "outcome.json") if (folder / "outcome.json").exists() else None
            if active:
                age = (datetime.now(timezone.utc) -
                       datetime.fromisoformat(live["updated"] if live else config["started"])).total_seconds()
                state = "stopping" if (folder / "stop").exists() else (
                    ("waiting" if age > 6 else "live") if live else
                    ("waiting" if age > 30 else "starting"))
                return {**config, "state": state, "live": live, "active": True, "error": None}
            return {**config, **(outcome or {"state": "failed", "error": "The server was interrupted."}),
                    "active": False, "live": live}

    def stop(self, sid):
        with self.lock:
            self._reap()
            folder = self.folder(sid)
            if self.current != sid:
                return self.status(sid)
            (folder / "stop").touch()
            try:
                self.proc.wait(timeout=7)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=2)
            return self.status(sid)

    def close(self):
        with self.lock:
            self._reap()
            if self.current:
                self.stop(self.current)


def sheet_value(value):
    return "'" + value if value.lstrip().startswith(("=", "+", "-", "@")) else value


def create_app(root=ROOT):
    store = Supervisor(Path(root))

    @asynccontextmanager
    async def lifespan(_app):
        yield
        store.close()

    app = FastAPI(title="Exam Monitor", version="2.0.0", lifespan=lifespan)
    app.state.supervisor = store
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        try:
            peer = request.client and ipaddress.ip_address(request.client.host)
            remote = not peer or not peer.is_loopback
        except ValueError:
            remote = True
        if remote:
            return JSONResponse({"detail": "This dashboard is local only."}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            expected = f"{request.url.scheme}://{request.headers.get('host')}"
            origin = request.headers.get("origin")
            if request.headers.get("x-proctor-request") != "1" or (
                    origin is not None and origin != expected):
                return JSONResponse({"detail": "Use the local dashboard to control capture."}, status_code=403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path != "/docs":
            response.headers["Content-Security-Policy"] = (
                "default-src 'self'; img-src 'self'; style-src 'self'; "
                "script-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        return response

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    @app.get("/dashboard", include_in_schema=False)
    def dashboard():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ok", "scope": "local"}

    @app.get("/api/sessions")
    def list_sessions():
        with store.lock:
            store._reap()
            if not store.root.exists():
                return {"sessions": [], "active": None}
            sessions = [store.status(p.name) for p in store.root.iterdir()
                        if SID.fullmatch(p.name) and not p.is_symlink() and (p / "session.json").is_file()]
            sessions.sort(key=lambda row: row["started"], reverse=True)
            return {"sessions": sessions, "active": store.current}

    @app.post("/api/sessions", status_code=201)
    def start(request: StartRequest):
        return store.start(request)

    @app.get("/api/sessions/{sid}")
    def session(sid: str):
        return store.status(sid)

    @app.post("/api/sessions/{sid}/stop")
    def stop(sid: str):
        return store.stop(sid)

    @app.get("/api/sessions/{sid}/events")
    def events(sid: str):
        return {"events": event_rows(store.folder(sid))}

    @app.get("/api/sessions/{sid}/preview")
    def preview(sid: str):
        with store.lock:
            state = store.status(sid)
            if not state["active"] or state["state"] != "live" or state["mode"] != "camera":
                raise HTTPException(404, "Live camera preview is not available.")
            try:
                jpeg = (store.folder(sid) / "preview.jpg").read_bytes()
            except FileNotFoundError:
                raise HTTPException(404, "Preview is not ready.")
            return Response(jpeg, media_type="image/jpeg")

    @app.get("/api/sessions/{sid}/evidence/{name}")
    def evidence(sid: str, name: str):
        folder = store.folder(sid)
        images = folder / "screenshots"
        path = images / name
        if (not IMAGE.fullmatch(name) or images.is_symlink() or path.is_symlink()
                or not path.is_file() or not load(folder / "session.json")["evidence"]):
            raise HTTPException(404, "Evidence not available.")
        return FileResponse(path, media_type="image/jpeg")

    @app.get("/api/sessions/{sid}/export")
    def export(sid: str, format: Literal["csv", "json"] = "csv"):
        state = store.status(sid)
        rows = event_rows(store.folder(sid))
        name = f"{state['exam_id']}-{sid[:8]}.{format}"
        headers = {"Content-Disposition": f'attachment; filename="{name}"'}
        if format == "json":
            return JSONResponse({"session": state, "events": rows,
                                 "notice": "Signals are not findings of misconduct."}, headers=headers)
        output = io.StringIO(newline="")
        writer = csv.writer(output)
        keys = ("time", "code", "category", "severity", "message", "image")
        writer.writerow(("exam_id", "student_id", "mode", *keys))
        for row in rows:
            writer.writerow(sheet_value(str(value or "")) for value in
                            (state["exam_id"], state["student_id"], state["mode"], *(row[k] for k in keys)))
        return Response("\ufeff" + output.getvalue(), media_type="text/csv", headers=headers)

    return app


app = create_app()
atexit.register(app.state.supervisor.close)
