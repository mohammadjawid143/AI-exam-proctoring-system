import tempfile
import time
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app

CONTROL = {"X-Proctor-Request": "1"}


class DashboardTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "web"
        self.app = create_app(self.root)
        self.client = TestClient(self.app, base_url="http://127.0.0.1",
                                 client=("127.0.0.1", 50000))
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def start(self, **extra):
        return self.client.post("/api/sessions", json=extra, headers=CONTROL)

    def wait_until(self, sid, predicate, timeout=9):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            result = self.client.get(f"/api/sessions/{sid}").json()
            if predicate(result):
                return result
            time.sleep(0.1)
        self.fail(f"Session did not reach expected state: {result}")

    def test_demo_from_start_to_export_and_restart(self):
        self.assertIn("Proctor review desk", self.client.get("/").text)
        self.assertEqual(self.client.get("/dashboard").status_code, 200)
        self.assertEqual(self.client.get("/static/app.js").status_code, 200)
        self.assertEqual(self.client.get("/api/sessions").json(), {"sessions": [], "active": None})
        start = self.start(exam_id="T-01", student_id="ST-01", evidence=True)
        self.assertEqual(start.status_code, 201)
        sid = start.json()["id"]
        self.assertFalse(start.json()["evidence"])
        self.assertEqual(self.start().status_code, 409)
        state = self.wait_until(sid, lambda result: result["state"] == "live" and result["live"]["frame"] >= 5)
        self.assertEqual(state["live"]["signals"]["objects"]["state"], "attention")
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/preview").status_code, 404)
        self.assertEqual(self.client.post(f"/api/sessions/{sid}/stop", headers=CONTROL).json()["state"], "finished")
        self.assertIsNone(self.client.get("/api/sessions").json()["active"])
        events = self.client.get(f"/api/sessions/{sid}/events").json()["events"]
        self.assertEqual([r["code"] for r in events], ["SYSTEM_START", "OBJECT_WARNING", "SYSTEM_END"])
        self.assertTrue(all(r["image"] is None for r in events))
        csv = self.client.get(f"/api/sessions/{sid}/export")
        self.assertIn("attachment;", csv.headers["content-disposition"])
        self.assertIn("T-01,ST-01,demo", csv.text)
        self.assertIn("not findings", self.client.get(f"/api/sessions/{sid}/export?format=json").json()["notice"])
        with TestClient(create_app(self.root), base_url="http://localhost",
                        client=("127.0.0.1", 50000)) as reopened:
            self.assertEqual(reopened.get(f"/api/sessions/{sid}").json()["state"], "finished")
        self.assertNotEqual(self.start().json()["id"], sid)

    def test_reject_invalid_controls_and_nonlocal_requests(self):
        self.assertEqual(self.client.post("/api/sessions", json={}).status_code, 403)
        cross = self.client.post("/api/sessions", json={}, headers={**CONTROL, "Origin":"https://example.com"})
        self.assertEqual(cross.status_code, 403)
        self.assertEqual(self.client.get("/api/health", headers={"Host":"example.com"}).status_code, 400)
        self.assertEqual(self.start(exam_id="../escape").status_code, 422)
        self.assertEqual(self.start(camera_index=-1).status_code, 422)
        self.assertEqual(self.start(mode="camera").status_code, 422)
        with TestClient(self.app, base_url="http://localhost",
                        client=("192.0.2.1", 50000)) as remote:
            self.assertEqual(remote.get("/api/health").status_code, 403)
        self.assertFalse(self.root.exists())

    def test_crash_is_reported_and_session_slot_is_released(self):
        sid = self.start().json()["id"]
        proc = self.app.state.supervisor.proc
        proc.kill()
        proc.wait(timeout=3)
        result = self.client.get(f"/api/sessions/{sid}").json()
        self.assertEqual(result["state"], "failed")
        self.assertIn("exited", result["error"])
        self.assertEqual(self.start().status_code, 201)

    def test_evidence_is_private_and_matches_event(self):
        sid = self.start().json()["id"]
        self.client.post(f"/api/sessions/{sid}/stop",headers=CONTROL)
        folder = self.root / sid
        screenshot = folder / "screenshots"
        screenshot.mkdir()
        name = "object_warning_20261221_100000.jpg"
        (screenshot / name).write_bytes(b"test-fixture")
        # Demo, even with a file present, does not expose screenshots.
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/evidence/{name}").status_code,404)
        from backend.runtime import load, save, event_rows
        config_path = folder / "session.json"
        save(config_path, {**load(config_path), "mode":"camera","evidence":True})
        with (folder / "log.txt").open("a",encoding="utf-8") as f:
            f.write(f"[2026-12-21 10:00:00] OBJECT_WARNING: Demo | Screenshot: {screenshot / name}\n")
            f.write("[2026-12-21 10:00:01] EYE_WARNING: Demo | Screenshot: unavailable\n")
        self.assertEqual(event_rows(folder)[-2]["image"], name)
        self.assertIsNone(event_rows(folder)[-1]["image"])
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/evidence/{name}").content,b"test-fixture")
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/evidence/session.json").status_code,404)
        try:
            (screenshot / "link.jpg").symlink_to(config_path)
        except OSError:
            return
        self.assertEqual(self.client.get(f"/api/sessions/{sid}/evidence/link.jpg").status_code,404)
