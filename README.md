# AI Exam Proctoring System

A local FastAPI workstation for reviewing exam-monitoring signals. Try the **synthetic demo** without downloading models or granting access to any recording device. Camera mode reuses the repository's existing computer-vision and audio modules.

> A detector flag is **not proof of cheating**. The workstation is intended for local research and supervised review, not automatic grading, disciplinary decisions, or remote surveillance.

![Live synthetic demo showing the monitor, detector signals, session controls, and timeline](docs/dashboard-demo.jpg)

## Run after downloading

[راهنمای فارسی نصب و اجرا](docs/QUICKSTART.fa.md)

Download **Code → Download ZIP** on GitHub, extract it, and open a terminal in the folder containing `run_dashboard.py`. A Git clone works the same way. Python 3.11 (64-bit) is recommended if you intend to install the detector stack.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
.\.venv\Scripts\python.exe run_dashboard.py
```

**macOS / Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-web.txt
.venv/bin/python run_dashboard.py
```

Open **http://127.0.0.1:8000** and click **Start demo**. A synthetic object flag appears after about five seconds, then audio and gaze examples follow. End the session to explore its persisted timeline, filter flags, and download CSV or JSON. Keep the terminal running. If port 8000 is busy, run with `--port 8010` and open the corresponding loopback URL.

## GitHub Actions: run, test and download

Open [Actions → Dashboard CI and package](https://github.com/mohammadjawid143/AI-exam-proctoring-system/actions/workflows/dashboard-ci.yml), choose
**Run workflow** on `main` (repository write access required), and wait for the jobs to pass.
Pushes to `main` run the same pipeline automatically; pull requests run the tests without
publishing a package.

- **AI-Exam-Proctoring** contains `AI-Exam-Proctoring.zip`. Download the artifact, extract it,
  and if you see a ZIP inside it, extract that one too. Then follow **Run after downloading** above.
- **synthetic-demo-reports** contains sample CSV and JSON downloaded from a real FastAPI process
  started from a fresh extraction of that ZIP. The reports contain only synthetic CI data.

GitHub Actions runs the test and exits. It is not a hosting service for this app and cannot access
your computer's camera or microphone. To use the dashboard, start the downloaded copy locally.

## Hosted FastAPI edition (Vercel)

The hosted build runs the dashboard and API on Python/FastAPI, including example
sessions, event timelines and CSV/JSON downloads. It is not a static preview.
The session API is deliberately synthetic-only; it has no camera, audio, or
media uploads. The browser cookie is short-lived simulation state, not an identity.

The hosted home page (also at `/live`) uses the visitor’s real camera or microphone. Select
one module, make a custom selection, or use **Select all**. Agree to use the selected
media, then choose **Start selected**. Face verification needs one reference photo of the
consenting participant. Use **Stop session** and **Download JSON** for the combined report.

| Browser module | What it measures |
| --- | --- |
| Eye gaze | MediaPipe iris/head tracking after 50 calibration frames. |
| Object detection | MediaPipe EfficientDet-Lite0 (COCO); selected categories are flagged for review after sustained detections. |
| Audio | Sustained sound above a calibrated microphone level, not speech detection or transcription. |
| Face verification | One-to-one local face embedding comparison with the provided photo; matches, mismatches and uncertain samples must not be treated as authentication. |
| Liveness | Interactive blink and head-turn challenge using real landmarks, not the desktop passive anti-spoof model. |

The browser downloads pinned model assets but does not upload or record camera frames,
audio, reference photos, or biometric templates. Reports distinguish completed checks,
review observations, and checks with insufficient coverage. These signals are not proof
of misconduct and this page is not a production exam security or identity system.
The synthetic sample remains at `/demo`. The original desktop models are configured separately.

```bash
python scripts/build_vercel.py .vercel-stage
cd .vercel-stage
vercel deploy --prod
```

To connect this repository to Vercel without the CLI, import the repository in
Vercel and set **Root Directory** to `deploy/vercel`. This checked-in bundle is
generated from the same source; CI checks that it matches a fresh build.

Sign in to Vercel for a persistent deployment. For a temporary, unlinked
deployment, use `vercel deploy --temporary` and claim it in your account before
it expires. To verify the deployed backend, open `/api/health` or `/docs`.
The staging folder is generated from a small allowlist; do not deploy the
desktop launcher or copy your reports, enrollments, model files, or credentials.

## Browser-only demo

This separate build demonstrates the same review desk using anonymous synthetic events.
It has no backend, recording permissions, or participant data; refreshing discards the
tab's sample sessions. For real monitoring use the local FastAPI setup above.

```bash
python demo/build.py demo-dist
```

Open `demo-dist/index.html` in a browser, or serve that directory with a static host.
Click **Start demo**, wait for the example flags, then select **End active session**.
Filter the timeline and use **CSV** or **JSON** to download a sample report.

## Hosted browser workspace

On the hosted workspace, the camera runs in the browser. Object detection uses
EfficientDet-Lite0, not the desktop YOLO path. It counts separate visible people
and can flag a second person, a phone, a book, or a laptop for human review. A
brief, strong prediction can show a red indicator; repeated detections are
logged in the session report. Objects outside the frame or unsupported object
types may not be detected.

Face verification compares one consenting participant to a locally selected
photo. It pauses when the frame has no face, more than one face, or poor
framing, and requires three recent, consistent comparisons before reporting a
likely match or mismatch. Neither module establishes that cheating occurred.

## Monitor a real local camera

1. Install `requirements-camera.txt` with the same virtual environment Python (in addition to the web dependencies). This gives you camera preview without the optional AI stack.
2. Restart the dashboard, choose **Local camera**, and uncheck any detector you haven't installed. Camera index `0` is usually the default. Close video-call apps first and grant camera access to Python/your terminal if the OS asks.
3. Enter the exam and candidate IDs. Inform the participant about each enabled detector and whether flagged screenshots will be retained, obtain their agreement, and then start the session. Enable microphone, identity, liveness or screenshot retention only when needed. Evidence is off by default.

For the optional detectors, install `requirements.txt` in a **Python 3.11** virtual environment. The pinned ML packages may not provide wheels on every OS/architecture.

| Signal | Additional setup |
| --- | --- |
| Gaze | MediaPipe; calibrates from the live feed. |
| Objects | Ultralytics; supply trusted `yolo11s.pt` or `yolo11n.pt` at the project root or under `models/`. If neither is present, the detector may download YOLO11n from its upstream source. |
| Identity | DeepFace and an enrolled reference photo. From the project folder, run `python -m face_detection.register_student` with that environment to enroll a consenting participant; use the same candidate ID for monitoring. Some DeepFace weights are downloaded on first use. |
| Liveness | Place a compatible, trusted `model.h5` under `face_detection/models/`. The custom liveness weights are **not included**; leave this option off if you don't have them. |
| Audio | A working default microphone and PortAudio (on Linux, install your distribution's PortAudio runtime). The detector reports voice/noise metrics; the dashboard does not save or stream microphone audio. |

The camera and microphone must be on the computer running FastAPI. This is **not** a hosted, multi-student or remote-browser capture product. Use one launcher process; do not publish it on a network, reverse proxy it, or run it with multiple workers. The server binds only to loopback, and the dashboard/API do not provide multi-user login.

## Records and review

- Sessions started in the browser are kept separately under `reports/web/<session-id>/`, even when the same IDs are reused. Sessions persist across restarts. The live camera preview is not archived; it is overwritten during capture and removed when the run ends.
- The timeline separates detector flags from errors and information. A visual flag links to its analyzed frame only if screenshot capture was enabled and the file was written; no other frame is substituted. Audio flags have no image.
- CSV and JSON exports describe events and metadata, not image or audio files. Old desktop runs remain unchanged on disk under `reports/exams/`; the new history lists web sessions only.
- Keep those folders local and restrict access at the OS level. Use pseudonymous candidate IDs. Back up or remove session folders only after exiting the server and in line with your retention policy. Do not commit participant details, photos, reports, or model files.
- If a detector fails during setup, check its status card and the **Errors** filter. For capture startup failures see the reported reason and the local session's `worker.log`. When no camera is available use the demo to verify the web installation.

## Development

- `backend/main.py`: local API, session lifecycle and report delivery. OpenAPI JSON at `/openapi.json`; Swagger UI at `/docs` uses its standard CDN assets.
- `backend/worker.py`: isolated synthetic demo or local camera runner.
- `backend/static/`: responsive UI (no frontend build step or CDN needed).
- `core/`: the existing detector pipeline and asynchronous reporting.
- The original desktop entry points remain available: `python main.py` or `python run_exam.py --student-id STU001 --exam-id EXAM-001`.

```bash
python -m pip install -r requirements-test.txt -r requirements-camera.txt
python -m unittest discover -s tests -v
```

The tests cover session lifecycle, persistence, reporting, local access boundaries, and synthetic-frame capture. They do not measure classifier performance or validate a particular physical webcam/microphone.

## Project notes

Developed by Mohammad Jawid. This is an educational research project. Lighting, camera angle, hardware, and background noise can affect the detector outputs. Real institutional use would need separate privacy, accessibility, bias, security, and reliability validation.
