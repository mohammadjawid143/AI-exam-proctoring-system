"""Synthetic frames exercise the real capture adapter without camera hardware."""
import tempfile
import unittest
from unittest.mock import patch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None


@unittest.skipIf(cv2 is None, "Install requirements-camera.txt for the capture adapter tests")
class CameraAdapterTest(unittest.TestCase):
    def test_headless_preview_stops_and_flushes_logs(self):
        from core.proctoring_system import ProctoringSystem

        class Camera:
            def __init__(self):
                self.released = False
            def isOpened(self):
                return True
            def set(self, *_):
                return True
            def read(self):
                return True, np.zeros((80, 120, 3), dtype=np.uint8)
            def release(self):
                self.released = True

        camera = Camera()
        frames = []
        with tempfile.TemporaryDirectory() as directory:
            system = ProctoringSystem("Student-01","Exam-01", enable_face=False, enable_eye=False,
                                     enable_object=False, enable_audio=False, report_dir=directory,
                                     capture_evidence=False)
            with patch("cv2.VideoCapture", return_value=camera), patch("cv2.imshow") as popup:
                system.run(preview=lambda frame, data: frames.append((frame.shape,data)),
                           should_stop=lambda: len(frames) >= 3)
                popup.assert_not_called()
            self.assertTrue(camera.released)
            self.assertEqual(frames[-1][1]["frame"], 3)
            self.assertEqual(frames[-1][1]["signals"]["audio"]["state"], "disabled")
            with open(system.log_path, encoding="utf-8") as file:
                self.assertIn("SYSTEM_END", file.read())
            self.assertEqual(system.save_screenshot(camera.read()[1], "test"),"unavailable")

    def test_worker_preserves_exact_source_frame(self):
        from core.async_workers import LatestFrameWorker
        from threading import Event
        from time import monotonic, sleep

        proceed = Event()
        def process(frame):
            proceed.wait(2)
            return {"pixel": int(frame[0,0,0])}
        worker = LatestFrameWorker("test",process)
        worker.start()
        try:
            original = np.full((8,8,3),7,dtype=np.uint8)
            worker.submit(original)
            original.fill(9)
            proceed.set()
            deadline = monotonic()+3
            while worker.get_latest_result() is None and monotonic()<deadline:
                sleep(0.015)
            got = worker.get_latest_result()
            self.assertEqual(got["pixel"],7)
            self.assertEqual(int(got["evidence_frame"][0,0,0]),7)
        finally:
            worker.stop()
