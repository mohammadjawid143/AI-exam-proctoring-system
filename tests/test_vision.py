"""Regression tests without a camera, microphone, downloads or personal photos."""
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from core.observations import ObservationWindow
from core.proctoring_system import ProctoringSystem
from face_detection.verification import FaceVerifier, framing_hint, quality_hint
from object_detection.cheating_object_detector import CheatingObjectDetector, letterbox, restore_box


class IdentityTest(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)
        self.face = np.array([235,110,160,210,280,180,350,180,315,230,290,270,340,270,.96])
        self.locator = Mock()
        self.locator.locate.return_value = [self.face]
        self.recognizer = Mock()
        self.recognizer.feature.return_value = np.ones((1,128))
        self.recognizer.match.return_value = .8
        for stub in (patch("face_detection.verification.FaceLocator", return_value=self.locator),
                     patch("face_detection.verification.require_model", return_value="model"),
                     patch("cv2.FaceRecognizerSF.create", return_value=self.recognizer),
                     patch("face_detection.verification.quality_hint", return_value=None)):
            stub.start()
            self.addCleanup(stub.stop)

    def test_reference_is_cached_and_consecutive_frames_required(self):
        verifier = FaceVerifier(reference=self.frame)
        self.assertEqual([verifier.verify_frame(self.frame)["verified"] for _ in range(3)],
                         [False, False, True])
        self.assertEqual(self.recognizer.feature.call_count, 4)
        self.recognizer.match.return_value = .12
        self.assertFalse(verifier.verify_frame(self.frame)["verified"])
        self.assertEqual(verifier.verify_frame(self.frame)["review"], "mismatch")
        self.recognizer.match.return_value = .36
        self.assertIsNone(verifier.verify_frame(self.frame)["review"])

    def test_missing_multiple_and_invalid_reference_never_match(self):
        verifier = FaceVerifier(reference=self.frame)
        for count, issue in [(0,"missing"),(2,"multiple")]:
            self.locator.locate.return_value = [self.face]*count
            result = verifier.verify_frame(self.frame)
            self.assertFalse(result["verified"])
            self.assertEqual(result["review"], issue)
            self.assertEqual(len(result["boxes"]), count)
            with self.assertRaises(ValueError):
                FaceVerifier(reference=self.frame)
        self.recognizer.match.assert_not_called()

    def test_guide_only_requires_no_enrollment_and_never_verifies(self):
        result = FaceVerifier().verify_frame(self.frame)
        self.assertFalse(result["verified"])
        self.assertEqual(result["status"], "One face in position")
        self.recognizer.feature.assert_not_called()

    def test_quality_and_framing(self):
        self.assertIn("lighting", quality_hint(self.frame))
        self.assertIsNone(framing_hint(self.face,640,480))
        off_center = self.face.copy()
        off_center[0] = 10
        self.assertIn("Center", framing_hint(off_center,640,480))
        self.locator.locate.return_value = [off_center]
        result = FaceVerifier().verify_frame(self.frame)
        self.assertIsNone(result["review"])
        self.assertFalse(result["verified"])


class ObjectTest(unittest.TestCase):
    def test_letterbox_roundtrip_and_padding(self):
        for h,w in [(720,1280), (721,401), (481,639)]:
            image,t = letterbox(np.zeros((h,w,3),np.uint8),640)
            self.assertEqual(image.shape,(640,640,3))
            left,top,sx,sy=t
            box=(left+sx*10,top+sy*12,left+sx*(w-4),top+sy*(h-6))
            self.assertEqual(restore_box(box,t,w,h),(10,12,w-4,h-6))
        self.assertIsNone(restore_box((0,0,140,30),(0,140,.5,.5),1280,720))

    @patch.dict("os.environ", {"PROCTOR_PROHIBITED":"cell phone,book"})
    def test_model_filter_and_phone_recheck(self):
        net = Mock()
        net.get_inputs.return_value = [Mock(shape=[1,3,640,640])]
        net.get_outputs.return_value = [Mock(shape=[1,300,6])]
        runtime = Mock()
        runtime.InferenceSession.return_value = net
        with patch.dict("sys.modules", {"onnxruntime":runtime}):
            detector = CheatingObjectDetector("test.onnx",warmup=False)
        # Two independent passes. Only the overlapping phone in the crop qualifies.
        first = np.array([[300,300,340,350,.13,67],[0,0,100,100,.9,0],
                          [0,0,10,10,.99,62],[0,0,100,100,.25,73]])
        zoom = np.array([[0,0,30,30,.9,67],[280,270,360,370,.73,67]])
        net.run.side_effect = [[first[None]], [zoom[None]]]
        flag, items = detector.detect_objects(np.zeros((640,640,3),np.uint8))
        self.assertTrue(flag)
        self.assertEqual([x["name"] for x in items], ["person","cell phone"])
        self.assertEqual(items[1]["box"], (300,300,340,350))
        self.assertEqual(detector.detect_objects(None), (False,[]))

    def test_unique_samples_recent_and_per_class(self):
        window = ObservationWindow()
        def check(t,*names):
            return window.confirmed_labels([dict(name=n,is_cheating_object=True) for n in names],t)
        self.assertFalse(check(1,"book","book"))
        self.assertFalse(check(1,"book"))
        self.assertFalse(check(1.2,"cell phone"))
        self.assertEqual(check(1.4,"book"), {"book"})
        self.assertFalse(check(3.1,"book"))
        self.assertFalse(check(3.4))

    def test_face_warnings_need_continuity(self):
        window = ObservationWindow()
        for t,key in [(1,"missing"), (2,"multiple"), (3,"multiple"), (4,None), (5,"missing"), (7,"missing")]:
            self.assertFalse(window.sustained_face_issue(key,t))
        self.assertTrue(window.sustained_face_issue("missing",8.5))

    def test_scaled_preview_and_stale_suppression(self):
        with tempfile.TemporaryDirectory() as folder:
            system = ProctoringSystem("S","T",enable_eye=False,enable_audio=False,enable_face=False,
                                      enable_object=False,report_dir=folder,capture_evidence=False)
            system.enable_object = True
            system.object_worker = Mock()
            system.object_worker.get_latest_result.return_value = {
                "captured_at":10,"shape":(720,1280),"person_count":0,
                "detected_objects":[dict(name="book",confidence=.9,is_cheating_object=True,
                                         box=(320,200,640,400))]}
            frame = np.zeros((360,640,3),np.uint8)
            with patch("core.proctoring_system.time.monotonic",return_value=10.1):
                system._apply_object_result(frame)
                system._apply_object_result(frame)
                self.assertFalse(system.last_object_warning)
                system.draw_detections(frame)
                self.assertTrue(frame[200,320].any())
            with patch("core.proctoring_system.time.monotonic",return_value=12):
                system._apply_object_result(frame)
                self.assertFalse(system.last_detected_objects)
                self.assertTrue(system.object_error)
