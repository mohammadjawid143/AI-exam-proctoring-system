"""COCO YOLO26 end-to-end ONNX inference and optional Ultralytics .pt support."""
import os
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
COCO = {0: "person", 62: "tv", 63: "laptop", 65: "remote", 67: "cell phone", 73: "book"}
THRESHOLDS = {"cell phone": .26, "book": .32, "laptop": .40, "tv": .45,
              "remote": .38, "monitor": .45, "person": .45}


def model_path_for_session():
    configured = os.getenv("PROCTOR_YOLO_MODEL")
    if configured:
        return Path(configured)
    for name in ("yolo26s.onnx", "yolo26n.onnx", "yolo26s.pt", "yolo26n.pt", "yolo11s.pt", "yolo11n.pt"):
        for folder in (ROOT / "models", ROOT):
            if (folder / name).is_file():
                return folder / name
    raise FileNotFoundError("YOLO model missing. Run python scripts/setup_models.py")


def letterbox(frame, size):
    h, w = frame.shape[:2]
    scale = size / max(h, w)
    rw, rh = max(1, round(w*scale)), max(1, round(h*scale))
    left, top = (size-rw)//2, (size-rh)//2
    image = np.full((size, size, 3), 114, dtype=np.uint8)
    cv2.resize(frame, (rw, rh), dst=image[top:top+rh, left:left+rw])
    return image, (left, top, rw/w, rh/h)


def restore_box(coords, transform, w, h):
    left, top, sx, sy = transform
    x1, y1, x2, y2 = coords
    x1, x2 = (min(w-1, max(0, round((float(x)-left)/sx))) for x in (x1, x2))
    y1, y2 = (min(h-1, max(0, round((float(y)-top)/sy))) for y in (y1, y2))
    if x1 < x2 and y1 < y2:
        return x1, y1, x2, y2
    return None


class CheatingObjectDetector:
    def __init__(self, model_path=None, confidence_threshold=None, img_size=640, skip_frames=1,
                 iou_threshold=.45, warmup=True, show_only_relevant=True, class_conf_overrides=None):
        path = Path(model_path) if model_path else model_path_for_session()
        self.model_name = path.name
        self.img_size = img_size
        self.skip_frames = max(1, int(skip_frames))
        self.iou_threshold = iou_threshold
        self.show_only_relevant = show_only_relevant
        self.onnx = path.suffix.lower() == ".onnx"
        self.reset()
        if self.onnx:
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = min(4, max(1, (os.cpu_count() or 2)//2))
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self.model = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
            model_input = self.model.get_inputs()[0]
            self.input_name = model_input.name
            output = self.model.get_outputs()[0]
            if model_input.shape != [1, 3, img_size, img_size] or len(output.shape) != 3 or output.shape[-1] != 6:
                raise ValueError("Expected an end-to-end COCO YOLO26 ONNX model with [1,N,6] output")
            self.names = COCO
        else:
            from ultralytics import YOLO
            self.model = YOLO(str(path))
            self.names = {i: name.strip().lower() for i, name in self.model.names.items()}

        rule = os.getenv("PROCTOR_PROHIBITED")
        if rule is not None:
            self.cheating_objects = {s.strip().lower() for s in rule.split(",") if s.strip()}
            unsupported = self.cheating_objects - set(self.names.values())
            if unsupported or "person" in self.cheating_objects:
                raise ValueError(f"Unsupported prohibited classes: {sorted(unsupported or {'person'})}")
        else:
            self.cheating_objects = (set(THRESHOLDS) - {"person"}) & set(self.names.values())
        if not self.cheating_objects:
            raise ValueError("No supported prohibited classes. Check PROCTOR_PROHIBITED")
        self.relevant_objects = self.cheating_objects | {"person"}
        self.thresholds = {i: (class_conf_overrides or {}).get(name, THRESHOLDS.get(name, .40)
                           if confidence_threshold is None else confidence_threshold)
                           for i, name in self.names.items()
                           if name in self.relevant_objects or not show_only_relevant}
        if not all(0 < x <= 1 for x in self.thresholds.values()):
            raise ValueError("Confidence must be in (0, 1]")
        self.min_score = min(self.thresholds.values())
        if warmup:
            self._predict(np.zeros((img_size, img_size, 3), dtype=np.uint8))

    def _predict(self, frame):
        if self.onnx:
            padded, transform = letterbox(frame, self.img_size)
            blob = cv2.dnn.blobFromImage(padded, 1/255, swapRB=True)
            rows = self.model.run(None, {self.input_name: blob})[0][0]
            return rows, transform
        # Ultralytics already restores xyxy to the source dimensions.
        result = self.model.predict(source=frame, imgsz=self.img_size, conf=self.min_score,
                                    iou=self.iou_threshold, rect=True, verbose=False,
                                    classes=list(self.thresholds), device=os.getenv("PROCTOR_DEVICE", "cpu"))[0]
        return result.boxes.data.cpu().numpy(), (0, 0, 1, 1)

    def _recheck_phone(self, frame, rows, transform):
        # At most one extra inference. Small handheld objects lose detail in the
        # full-frame resize. A weak proposal alone can never trigger a flag.
        h, w = frame.shape[:2]
        side = min(w, h, max(256, round(max(w, h)/2)))
        candidates = rows[(rows[:, 5] == 67) & (rows[:, 4] >= .08) & (rows[:, 4] < self.thresholds[67])]
        if not len(candidates) or side >= .8*max(w, h):
            return None
        proposal = candidates[candidates[:, 4].argmax()]
        if not np.isfinite(proposal).all():
            return None
        box = restore_box(proposal[:4], transform, w, h)
        if not box:
            return None
        x, y, r, b = box
        if max(r-x, b-y) > side/3:
            return None
        left = max(0, min((x+r-side)//2, w-side))
        top = max(0, min((y+b-side)//2, h-side))
        zoom, coords = self._predict(frame[top:top+side, left:left+side])
        for row in zoom:
            if row[5] != 67 or row[4] < self.thresholds[67] or not np.isfinite(row).all():
                continue
            local = restore_box(row[:4], coords, side, side)
            if not local:
                continue
            u, v, t, z = local
            u, t, v, z = u+left, t+left, v+top, z+top
            inter = max(0, min(r,t)-max(x,u)) * max(0, min(b,z)-max(y,v))
            if inter >= .20 * ((r-x)*(b-y) + (t-u)*(z-v) - inter):
                return dict(name="cell phone", confidence=float(row[4]), box=(u,v,t,z), is_cheating_object=True)
        return None

    def detect_objects(self, frame):
        if frame is None or not frame.size:
            self.reset()
            return self._last_result
        self._frame_count += 1
        if (self._frame_count - 1) % self.skip_frames:
            return self._last_result
        rows, transform = self._predict(frame)
        h, w = frame.shape[:2]
        found = []
        for row in rows[rows[:, 4] >= self.min_score]:
            if not np.isfinite(row).all():
                continue
            score, cls = float(row[4]), int(row[5])
            if cls not in self.thresholds or score < self.thresholds[cls]:
                continue
            box = restore_box(row[:4], transform, w, h)
            if box:
                name = self.names[cls]
                found.append({"name": name, "confidence": score, "box": box,
                              "is_cheating_object": name in self.cheating_objects})
        if self.onnx and "cell phone" in self.cheating_objects and not any(o["name"] == "cell phone" for o in found):
            phone = self._recheck_phone(frame, rows, transform)
            if phone:
                found.append(phone)
        self._last_result = (any(x["is_cheating_object"] for x in found), found)
        return self._last_result

    def reset(self):
        self._frame_count = 0
        self._last_result = False, []
