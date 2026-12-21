"""One-to-one, on-device verification using OpenCV's YuNet and SFace."""
from collections import deque
from pathlib import Path
from statistics import median
import time

import cv2
import numpy as np

from face_detection.student_manager import find_student_by_id

MODELS = Path(__file__).resolve().parents[1] / "models"
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = MODELS / "face_recognition_sface_2021dec.onnx"


def require_model(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path.name}. Run python scripts/setup_models.py")
    return str(path)


def framing_hint(face, width, height, *, reference=False):
    x, y, w, h, lx, ly, rx, ry, nx, _ = face[:10]
    if min(x, y, width - x - w, height - y - h) < 0 or h > height * .93:
        return "Keep your whole face in view"
    if min(w, h) < 72 or (not reference and h < height * .22):
        return "Move closer to the camera"
    if not reference and (abs((x + w/2) / width - .5) > .22 or
                          abs((y + h/2) / height - .47) > .24):
        return "Center your face in the guide"
    span = rx - lx
    if span < .26*w or abs(ry-ly) > .40*span or abs(nx-(lx+rx)/2) > .36*span:
        return "Face forward and keep your head level"
    return None


def quality_hint(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if not 40 < gray.mean() < 225 or gray.std() < 14:
        return "Adjust the lighting on your face"
    if cv2.Laplacian(gray, cv2.CV_32F).var() < 22:
        return "Hold still and check camera focus"
    return None


class FaceLocator:
    def __init__(self):
        self.detector = cv2.FaceDetectorYN.create(require_model(YUNET), "", (640, 480), .80, .3, 500)

    def locate(self, frame):
        if frame is None or not frame.size:
            raise ValueError("Empty camera frame")
        h, w = frame.shape[:2]
        scale = min(1, 640/max(w, h))
        image = cv2.resize(frame, (round(w*scale), round(h*scale))) if scale < 1 else frame
        ih, iw = image.shape[:2]
        self.detector.setInputSize((iw, ih))
        _, faces = self.detector.detect(image)
        if faces is None:
            return []
        # Restore both the box and all five landmarks before alignment.
        faces[:, :14:2] *= w/iw
        faces[:, 1:14:2] *= h/ih
        return faces


class FaceVerifier:
    # Cosine similarity. Leave room for uncertainty around the OpenCV LFW example.
    MATCH = .40
    REVIEW = .30

    def __init__(self, student_id=None, *, reference=None):
        self.locator = FaceLocator()
        self.recognizer = None
        self.reference = None
        self.scores = deque(maxlen=3)
        self.previous = None
        if student_id is not None:
            student = find_student_by_id(student_id)
            if not student or not student.get("profile_image_path"):
                raise ValueError("Enroll this candidate first or select face positioning only")
            data = np.fromfile(student["profile_image_path"], dtype=np.uint8)
            reference = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
            if reference is None:
                raise ValueError("Cannot read the enrolled photo")
        if reference is not None:
            self.recognizer = cv2.FaceRecognizerSF.create(require_model(SFACE), "")
            faces = self.locator.locate(reference)
            if len(faces) != 1:
                raise ValueError("Reference photo must contain exactly one face")
            hint, crop = self._crop(reference, faces[0], reference=True)
            if hint:
                raise ValueError(f"Retake the reference photo. {hint}")
            self.reference = self.recognizer.feature(crop).copy()

    def _crop(self, frame, face, reference=False):
        hint = framing_hint(face, *frame.shape[1::-1], reference=reference)
        if hint or self.recognizer is None:
            return hint, None
        crop = self.recognizer.alignCrop(frame, face)
        return quality_hint(crop), crop

    def verify_frame(self, frame):
        now = time.monotonic()
        if self.previous is None or now - self.previous > 1.5:
            self.scores.clear()
        self.previous = now
        try:
            faces = self.locator.locate(frame)
            h, w = frame.shape[:2]
            result = dict(verified=False, distance=None, threshold=1-self.MATCH, review=None,
                          boxes=[(x/w, y/h, (x+fw)/w, (y+fh)/h) for x,y,fw,fh,*_ in faces])
            if len(faces) != 1:
                self.scores.clear()
                return dict(result, status="Multiple faces detected" if len(faces) else "No face detected",
                            review="multiple" if len(faces) else "missing")
            hint, crop = self._crop(frame, faces[0])
            if hint:
                self.scores.clear()
                return dict(result, status=hint)
            if self.recognizer is None:
                return dict(result, status="One face in position")
            feature = self.recognizer.feature(crop)
            score = self.recognizer.match(self.reference, feature, cv2.FaceRecognizerSF_FR_COSINE)
            if not np.isfinite(score):
                raise ValueError("Invalid face similarity")
            self.scores.append(score)
            if len(self.scores) < 3:
                return dict(result, status=f"Checking face {len(self.scores)}/3")
            typical = median(self.scores)
            result["distance"] = 1 - typical
            if min(typical, score) >= self.MATCH:
                return dict(result, status="Student Verified", verified=True)
            if max(typical, score) <= self.REVIEW:
                return dict(result, status="Possible reference mismatch", review="mismatch")
            return dict(result, status="Uncertain comparison")
        except Exception:
            self.scores.clear()
            raise


def draw_faces(frame, boxes, *, guide=False, verified=False):
    """Use relative coordinates so preview resizing does not shift the boxes."""
    h, w = frame.shape[:2]
    if guide:
        cv2.ellipse(frame, (w//2, round(h*.47)), (round(min(w*.31, h*.26)), round(h*.36)),
                    0, 0, 360, (220, 215, 145), 1, cv2.LINE_AA)
    color = (112, 225, 99) if verified else (0, 210, 255)
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(frame, (round(x1*w), round(y1*h)), (round(x2*w), round(y2*h)), color, 2)
