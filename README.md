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
media, then choose **Start selected**. Confirmed object observations show a red
alert and the object names on the live webcam preview. The preview shows a
green check for a current reference-photo match and a red × if verification
cannot be completed or the comparison does not match. Its border is red when an
enabled module reports a warning or error, green when all enabled checks have
current clear results, and neutral while a result is pending. The browser analyzes one
camera frame at a time; it does not draw old bounding boxes over newer video.
Face verification needs one reference photo of the
consenting participant. Use **Stop session** and **Download JSON** for the combined report.

| Browser module | What it measures |
| --- | --- |
| Eye gaze | MediaPipe iris/head tracking after 50 calibration frames. |
| Object detection | YOLO26n or YOLO26s COCO via ONNX Runtime Web. Repeated detections of phones, books, laptops, remote controls and TVs are flagged for review. |
| Audio | Sustained sound above a calibrated microphone level, not speech detection or transcription. |
| Face verification | SSD MobileNet V1, 68 landmarks, framing guidance and one-to-one comparison with the provided photo. Matches, mismatches and uncertain samples must not be treated as authentication. |
| Liveness | Interactive blink and head-turn challenge using real landmarks, not the desktop passive anti-spoof model. |

The live page offers **Auto**, **Lightweight**, and **Higher accuracy** for object detection.
Auto starts with YOLO26n on mobile, lower-power devices, or when data saving is on. On eligible
computers it warms up YOLO26s with a synthetic frame and falls back to YOLO26n if a second
inference exceeds 1.2 seconds or fails. The test uses no participant image. The selected model
is shown on its module card and in the session report; gaze and identity models are unchanged.

The browser downloads pinned object and identity models and their WASM runtimes from
the same Vercel site (under `/model-assets/v1/`). Vercel runs `python build_models.py`
at build time to verify those files. FastAPI streams the versioned files
from the built deployment; it does not contact the upstream model hosts at runtime. For a local hosted-build test, run that script from the
staging directory before starting Uvicorn. The MediaPipe gaze module still
fetches its own pinned assets separately.
The app does not upload or record camera frames,
audio, reference photos, or biometric templates. Reports distinguish completed checks,
review observations, and checks with insufficient coverage. These signals are not proof
of misconduct and this page is not a production exam security or identity system.
The synthetic sample remains at `/demo`. The original desktop models are configured separately.

```bash
python scripts/build_vercel.py .vercel-stage
cd .vercel-stage
vercel deploy --prod
```

### Organizer exam links

In **Organizer setup** on the hosted live page, add an exam title and one question per line.
An organizer can request **fullscreen**, **recording of the exam tab**, or both. Share the
generated participant link only with the intended people: anyone holding it can read the
questions and options. The browser reads them from the link, not a server-side exam account.

Participants explicitly allow their own devices and, for capture, choose **This Tab** in a
supporting desktop Chrome/Edge version. The tab identity is verified before recording. Other
tabs, windows, screens, and audio tracks are not recorded. After checks and calibration,
fullscreen sessions start with a separate user click. Exiting fullscreen pauses the question
view; fullscreen and visible/hidden transitions are logged for human review. An ordinary web
page cannot lock down the browser, stop users opening other tabs, or provide tamper-proof exam
enforcement. Captured video and answers stay in browser memory and are downloaded separately,
not uploaded or submitted automatically. The tab recording caps at 45 minutes or 160 MiB.

To connect this repository to Vercel without the CLI, import the repository in
Vercel and set **Root Directory** to `deploy/vercel`. This checked-in bundle is
generated from the same source; CI checks that it matches a fresh build.

Sign in to Vercel for a persistent deployment. For a temporary, unlinked
deployment, use `vercel deploy --temporary` and claim it in your account before
it expires. To verify the deployed backend, open `/api/health` or `/docs`.
The staging folder is generated from a small allowlist; do not deploy the
desktop launcher or copy your reports, enrollments, private checkpoints, or credentials.

Browser asset sources and licenses: [ONNX Runtime](https://github.com/microsoft/onnxruntime/tree/v1.23.2),
[face-api](https://github.com/vladmandic/face-api/tree/v1.7.15),
[TensorFlow.js](https://github.com/tensorflow/tfjs/tree/tfjs-v4.22.0), and the
[pinned YOLO26n and YOLO26s ONNX exports (AGPL-3.0)](https://huggingface.co/besit/yolo-onnx/tree/a1aeb3042b111ffc6b3335aba96f55b83c66cb8e)
with [Ultralytics source and export implementation](https://github.com/ultralytics/ultralytics).
License texts accompany the assets.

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

## Monitor a real local camera

1. Install `requirements-camera.txt` with the same virtual environment Python (in addition to the web dependencies). This gives you camera preview without the optional AI stack.
2. Restart the dashboard, choose **Local camera**, and uncheck any detector you haven't installed. Camera index `0` is usually the default. Close video-call apps first and grant camera access to Python/your terminal if the OS asks.
3. Enter the exam and candidate IDs. Inform the participant about each enabled detector and whether flagged screenshots will be retained, obtain their agreement, and then start the session. Enable microphone, identity, liveness or screenshot retention only when needed. Evidence is off by default.

### Local face and object detection

In a Python 3.10 or 3.11 environment run these commands from the project directory.

```powershell
python -m pip install -r requirements-vision.txt
python scripts/setup_models.py
python run_dashboard.py
```

This installs the local web, OpenCV and ONNX stack. The setup script verifies the SHA-256 hashes of [OpenCV YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), [OpenCV SFace](https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface) and a [pinned ONNX export](https://huggingface.co/besit/yolo-onnx/tree/a1aeb3042b111ffc6b3335aba96f55b83c66cb8e) of [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/). Once installed these models work offline. The browser-only live page downloads its own weights and runtime. Review the respective model licenses before distribution.

Choose **Local camera**, then select **Face position** to see the guide without enrolling anyone. For a reference comparison run `python -m face_detection.register_student` first, press S on a clear centered view, then use the same ID and select **Position + identity**. The latter includes positioning. Leave gaze, audio and liveness off with this minimal install. A face match provides no liveness assurance.

The face detector runs on a smaller image, then restores five landmarks for alignment on the original. Only a single, clear, front-facing sample is compared with the cached reference. The median of three samples and the current score must agree. Cosine similarity of at least 0.40 suggests a match, at most 0.30 suggests a mismatch. These are starting points around the [OpenCV example](https://legacy-docs.opencv.org/4.7.0/d0/dd4/tutorial_dnn_face.html), not calibrated exam thresholds. Missing or multiple faces require 1.5 seconds for a timeline event, possible mismatches require two seconds.

YOLO26s uses a 640-pixel input and a second crop only for weak small phone proposals. A class must appear in the current sample and at least one of the previous two recent samples to produce an event. The desktop preview shows candidates in yellow and confirmed observations in red. Use the following optional PowerShell settings before starting the launcher.

```powershell
# Restrict the default list of cell phone, book, laptop, remote, tv
$env:PROCTOR_PROHIBITED = "cell phone,book,remote"
# Faster option on slower CPUs
python scripts/setup_models.py --size n
$env:PROCTOR_YOLO_MODEL = "models/yolo26n.onnx"
```

The built-in ONNX mapping covers the above [COCO classes](https://docs.ultralytics.com/datasets/detect/coco/) and counts people. For other items supply a trusted custom Ultralytics .pt checkpoint through `PROCTOR_YOLO_MODEL` and set `PROCTOR_PROHIBITED` to exact class names. The .pt path requires `ultralytics==8.4.64` and accepts `PROCTOR_DEVICE` (default cpu). To generate an independent ONNX export instead, install `ultralytics==8.4.64`, `torch==2.8.0`, `torchvision==0.23.0` and `onnx==1.19.1` in a separate environment. Run `python scripts/setup_models.py --export` and point the runtime to the printed path.

For all optional detectors use the additional packages in `requirements.txt` with **Python 3.11**. The pinned ML packages may not provide wheels on every OS/architecture.

| Signal | Additional setup |
| --- | --- |
| Gaze | MediaPipe; calibrates from the live feed. |
| Objects | Run the model setup above. Default YOLO26s, then YOLO26n, then local YOLO26/11 .pt weights. |
| Identity | Run model setup and enroll one reference. Face position alone needs only YuNet. |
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

Use `node --test demo/engine.test.cjs hosting/vercel/live/*.test.mjs` for the browser logic. For an offline sanity check with a local [COCO128 ZIP](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip), run `python scripts/benchmark_objects.py coco128.zip models/yolo26s.onnx`. It reports box matches at IoU ≥ 0.5, extra detections, misses and inference latency after warmup. COCO128 contains training images. Do not use it to estimate generalization to exams.

The tests cover session lifecycle, persistence, reporting, local access boundaries, synthetic-frame capture, face quality checks, temporal confirmation, and coordinate mapping. They do not measure classifier performance or validate a particular physical webcam/microphone.

## Project notes

Developed by Mohammad Jawid. This is an educational research project. Lighting, camera angle, hardware, and background noise can affect the detector outputs. Real institutional use would need separate privacy, accessibility, bias, security, and reliability validation.
