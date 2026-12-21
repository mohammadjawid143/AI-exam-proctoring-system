"""Verify the actual ZIP launcher over HTTP; use only synthetic input."""

import argparse
import csv
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def eventually(probe, expected, timeout=25):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        try:
            last = probe()
            if expected(last):
                return last
        except URLError as exc:
            last = exc
        time.sleep(0.15)
    raise RuntimeError(f"Timed out waiting for dashboard state: {last!r}")


def smoke(output):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"

    def request(path, body=None):
        if body is None:
            req = Request(base + path)
        else:
            req = Request(base + path, data=json.dumps(body).encode("utf-8"),
                          headers={"Content-Type": "application/json",
                                   "X-Proctor-Request": "1", "Origin": base})
        with urlopen(req, timeout=3) as response:
            return response.read(), response.headers

    def data(path, body=None):
        return json.loads(request(path, body)[0])

    with tempfile.TemporaryDirectory(prefix="proctor-ci-") as work:
        reports = Path(work) / "reports"
        env = {**os.environ, "PROCTOR_REPORT_ROOT": str(reports)}
        with tempfile.TemporaryFile(mode="w+b") as log:
            proc = subprocess.Popen(
                [sys.executable, str(ROOT / "run_dashboard.py"), "--port", str(port)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            session = None
            try:
                eventually(lambda: data("/api/health"),
                           lambda value: value == {"status": "ok", "scope": "local"})
                require(b"Proctor review desk" in request("/")[0], "Missing dashboard title")
                require(len(request("/static/app.js")[0]) > 0, "Missing dashboard script")
                require(len(request("/static/style.css")[0]) > 0, "Missing dashboard styles")
                require(data("/api/sessions") == {"sessions": [], "active": None},
                        "Smoke test requires an isolated report directory")
                started = data("/api/sessions", {"mode": "demo", "exam_id": "CI-DEMO",
                                                 "student_id": "SYNTHETIC"})
                session = "/api/sessions/" + started["id"]
                eventually(lambda: data(session + "/events")["events"],
                           lambda events: any(event["code"] == "OBJECT_WARNING" for event in events))
                require(data(session + "/stop", {})["state"] == "finished", "Session did not finish")
                report_path, session = session, None
                history = data("/api/sessions")
                require(history["active"] is None and history["sessions"][0]["id"] == started["id"],
                        "Finished session missing from history")
                raw_csv, csv_headers = request(report_path + "/export?format=csv")
                raw_json, json_headers = request(report_path + "/export?format=json")
                for headers, content_type in ((csv_headers, "text/csv"),
                                              (json_headers, "application/json")):
                    require(headers.get_content_type() == content_type, f"Expected {content_type}")
                    require(headers["Content-Disposition"].startswith("attachment;"), "Report is not downloadable")
                csv_rows = list(csv.DictReader(io.StringIO(raw_csv.decode("utf-8-sig"))))
                json_report = json.loads(raw_json)
                codes = [row["code"] for row in csv_rows]
                require({"SYSTEM_START", "OBJECT_WARNING", "SYSTEM_END"} <= set(codes), "CSV events incomplete")
                require(codes == [row["code"] for row in json_report["events"]], "CSV/JSON event mismatch")
                require(all(row["mode"] == "demo" and row["student_id"] == "SYNTHETIC"
                            for row in csv_rows), "Expected synthetic-only output")
                require(not any(row["image"] for row in json_report["events"]), "Unexpected image in demo")
                output.mkdir(parents=True, exist_ok=True)
                (output / "synthetic-demo.csv").write_bytes(raw_csv)
                (output / "synthetic-demo.json").write_bytes(raw_json)
                print("Verified launcher, dashboard assets, synthetic session, history, and CSV/JSON downloads.")
            except Exception:
                log.seek(0)
                print(log.read().decode("utf-8", errors="replace"), file=sys.stderr)
                raise
            finally:
                if session is not None:
                    try:
                        data(session + "/stop", {})
                    except OSError:
                        pass
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Destination for synthetic reports")
    smoke(parser.parse_args().output.resolve())
