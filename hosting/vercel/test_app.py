"""Run with the staged FastAPI app first on PYTHONPATH."""

import csv
import hashlib
import io
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import app

HOST = "https://example.com"
CONTROL = {"X-Proctor-Request": "1", "Origin": HOST}


class HostedAppTest(unittest.TestCase):
    def test_live_page_camera_is_document_scoped(self):
        with TestClient(app, base_url=HOST) as browser:
            home = browser.get("/demo")
            self.assertIn('href="/live"', home.text)
            self.assertEqual(home.headers["permissions-policy"], "camera=(), microphone=()")
            live = browser.get("/")
            self.assertEqual(live.content, browser.get("/live").content)
            self.assertEqual(live.status_code, 200)
            self.assertIn("Start selected", live.text)
            self.assertEqual(live.headers["permissions-policy"], "camera=(self), microphone=(self)")
            self.assertIn("default-src 'none'", live.headers["content-security-policy"])
            self.assertIn("Face verification reference", live.text)
            self.assertIn("form-action 'none'", live.headers["content-security-policy"])
            for path in ("/static/live.css", "/static/live.mjs", "/static/gaze.mjs", "/static/engines.mjs", "/static/modules.mjs", "/static/identity-worker.js", "/static/object-worker.js"):
                self.assertEqual(browser.get(path).status_code, 200)
            worker_policy = browser.get("/static/identity-worker.js").headers["content-security-policy"]
            self.assertIn("script-src blob: 'wasm-unsafe-eval'", worker_policy)
            self.assertNotIn("@vladmandic", live.headers["content-security-policy"])
            self.assertEqual(browser.post("/live", headers=CONTROL, content=b"frame").status_code, 405)

    def test_immutable_model_endpoint_only_serves_verified_bytes(self):
        from app import OBJECT_MODEL_SOURCES, verified_object_model

        expected = b"small fixture for testing the fixed public model route"
        verified_object_model.cache_clear()
        self.addCleanup(verified_object_model.cache_clear)
        with TestClient(app, base_url=HOST) as browser, \
              patch("app.OBJECT_MODEL_LENGTH", len(expected)), \
              patch("app.OBJECT_MODEL_SHA", hashlib.sha256(expected).hexdigest()), \
              patch("app.urlopen", side_effect=[io.BytesIO(b"incorrect"), io.BytesIO(expected)]) as fetch:
            path = "/models/objects-lite0-0720bf24.tflite"
            model = browser.get(path + "?source=https://invalid.example/")
            self.assertEqual(model.content, expected)  # TestClient transparently decodes gzip.
            self.assertEqual(model.headers["content-encoding"], "gzip")
            self.assertIn("immutable", model.headers["cache-control"])
            self.assertEqual([call.args[0].full_url for call in fetch.call_args_list], list(OBJECT_MODEL_SOURCES))
            self.assertEqual(browser.get(path).content, expected)
            self.assertEqual(fetch.call_count, 2)
            self.assertEqual(browser.post(path, headers=CONTROL, content=b"camera").status_code, 405)

    def test_real_backend_workflow_and_request_boundaries(self):
        with TestClient(app, base_url=HOST) as browser, patch("app.clock", return_value=1767225610) as now:
            self.assertEqual(browser.get("/api/health").json()["framework"], "FastAPI")
            self.assertIn("Hosted FastAPI", browser.get("/demo").text)
            self.assertNotIn('<option value="camera">', browser.get("/demo").text)
            self.assertEqual(browser.get("/static/app.js").status_code, 200)
            self.assertEqual(browser.post("/api/sessions", json={}).status_code, 403)
            cross = {**CONTROL, "Origin": "https://another.example"}
            self.assertEqual(browser.post("/api/sessions", json={}, headers=cross).status_code, 403)
            self.assertEqual(browser.post("/api/sessions", json={"mode": "camera"}, headers=CONTROL).status_code, 422)
            start = browser.post("/api/sessions", json={"mode": "demo", "student_id": "ignored"}, headers=CONTROL)
            self.assertEqual(start.status_code, 201)
            sid = start.json()["id"]
            self.assertEqual(start.json()["student_id"], "SAMPLE")
            self.assertEqual(browser.get("/api/sessions").json()["active"], sid)
            self.assertEqual(browser.post("/api/sessions", json={}, headers=CONTROL).status_code, 409)
            path = f"/api/sessions/{sid}"
            self.assertEqual(browser.get(path + "/preview").status_code, 404)
            now.return_value += 10
            ended = browser.post(path + "/stop", json={}, headers=CONTROL)
            self.assertEqual(ended.json()["state"], "finished")
            self.assertIsNone(browser.get("/api/sessions").json()["active"])
            report = browser.get(path + "/export?format=json").json()
            codes = [row["code"] for row in report["events"]]
            self.assertEqual(codes, ["SYSTEM_START", "OBJECT_WARNING", "AUDIO_WARNING",
                                     "GAZE_WARNING", "SYSTEM_END"])
            self.assertTrue(all(row["image"] is None for row in report["events"]))
            exported = browser.get(path + "/export")
            self.assertIn("attachment;", exported.headers["content-disposition"])
            parsed = list(csv.DictReader(io.StringIO(exported.content.decode("utf-8-sig"))))
            self.assertEqual(codes, [row["code"] for row in parsed])
            with TestClient(app, base_url=HOST) as other:
                self.assertEqual(other.get(path + "/export").status_code, 404)
            now.return_value += 3601
            self.assertEqual(browser.get(path).status_code, 404)


if __name__ == "__main__":
    unittest.main()
