"""One capture subprocess, launched by the FastAPI supervisor, never by a URL."""
import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from backend.runtime import SIGNALS, atomic, load, now, save


def demo(folder, config, stop):
    started = time.monotonic()
    last_tick = -1
    with (folder / "log.txt").open("a", encoding="utf-8") as log:
        def event(code, message):
            log.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {code}: {message}\n")
            log.flush()
        event("SYSTEM_START", "Synthetic demonstration started; no recording devices are used.")
        try:
            while not stop():
                step = int(time.monotonic() - started)
                cycle = step % 24
                if step != last_tick:
                    if cycle == 5:
                        event("OBJECT_WARNING", "Demo: simulated phone detection; no real image was captured.")
                    elif cycle == 10:
                        event("AUDIO_WARNING", "Demo: simulated speech activity.")
                    elif cycle == 15:
                        event("EYE_WARNING", "Demo: simulated sustained off-centre gaze.")
                    last_tick = step
                labels = ("Calibrated", "Review: simulated phone" if 5 <= cycle <= 8 else "Clear",
                          "Demo match", "Demo live", "Demo speech" if 10 <= cycle <= 13 else "Quiet")
                signals = {key: {"label": val, "state": "attention" if
                           (key == "objects" and 5 <= cycle <= 8) or
                           (key == "audio" and 10 <= cycle <= 13) or
                           (key == "gaze" and 15 <= cycle <= 18) else "ready",
                           "detail": "Simulated"} for key, val in zip(SIGNALS, labels)}
                if 15 <= cycle <= 18:
                    signals["gaze"]["label"] = "Demo off-centre"
                save(folder / "live.json", {"fps": None, "frame": step, "signals": signals, "updated": now()})
                time.sleep(0.35)
        finally:
            event("SYSTEM_END", "Synthetic demonstration ended.")


def capture(folder, config, stop):
    try:
        import cv2
        from core.proctoring_system import ProctoringSystem
    except ImportError as exc:
        raise RuntimeError("Install requirements-camera.txt (or use Demo without camera dependencies).") from exc
    system = ProctoringSystem(config["student_id"], config["exam_id"],
                             enable_face=config["identity"], enable_eye=config["gaze"],
                             enable_object=config["objects"], enable_audio=config["audio"],
                             enable_liveness=config["liveness"],
                             report_dir=str(folder), capture_evidence=config["evidence"])
    last = 0.0

    def preview(frame, state):
        nonlocal last
        tick = time.monotonic()
        if tick - last < 0.20:
            return
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 76])
        if not ok:
            raise RuntimeError("The camera preview could not be encoded.")
        atomic(folder / "preview.jpg", jpeg.tobytes())
        save(folder / "live.json", {**state, "updated": now()})
        last = tick

    if not stop():
        system.run(preview=preview, should_stop=stop, camera_index=config["camera_index"])


def main():
    folder = Path(sys.argv[1]).resolve()
    config = load(folder / "session.json")
    signal_stop = threading.Event()

    def stop(*_):
        signal_stop.set()

    def watch_parent():
        # The supervisor holds stdin open for the lifetime of this subprocess.
        # EOF also stops the capture if the server is closed unexpectedly.
        os.read(sys.stdin.fileno(), 1)
        stop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    threading.Thread(target=watch_parent, daemon=True).start()

    def should_stop():
        return signal_stop.is_set() or (folder / "stop").exists()

    try:
        if config["mode"] == "demo":
            demo(folder, config, should_stop)
        else:
            capture(folder, config, should_stop)
    except Exception as exc:
        save(folder / "outcome.json", {"state": "failed", "ended": now(),
                                     "error": " ".join(str(exc).split())[:400] or type(exc).__name__})
        raise
    else:
        save(folder / "outcome.json", {"state": "finished", "ended": now(), "error": None})
    finally:
        (folder / "preview.jpg").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
