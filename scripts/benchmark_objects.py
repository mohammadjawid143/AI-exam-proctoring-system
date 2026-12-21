"""Compare installed detectors on a local COCO128 ZIP without extracting images."""
import argparse
from collections import Counter
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from object_detection.cheating_object_detector import CheatingObjectDetector, COCO


def iou(a, b):
    x, y, r, s = a
    u, v, t, z = b
    area = max(0, min(r,t)-max(x,u)) * max(0, min(s,z)-max(y,v))
    return area / ((r-x)*(s-y) + (t-u)*(z-v) - area)


def evaluate(model, archive):
    detector = CheatingObjectDetector(model)
    actual, predictions, hits = Counter(), Counter(), Counter()
    timings = []
    for name in sorted(archive.namelist()):
        if not name.endswith(".jpg") or "/images/train2017/" not in name:
            continue
        image = cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        labels = name.replace("/images/", "/labels/")[:-4] + ".txt"
        targets = []
        if labels in archive.namelist():
            for line in archive.read(labels).decode().splitlines():
                if not line.strip():
                    continue
                cls, x, y, bw, bh = map(float, line.split())
                label = COCO.get(int(cls))
                if label in detector.cheating_objects:
                    actual[label] += 1
                    targets.append((label, ((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h)))
        start = perf_counter()
        _, objects = detector.detect_objects(image)
        timings.append((perf_counter()-start)*1000)
        for obj in sorted(objects, key=lambda item: -item["confidence"]):
            if not obj["is_cheating_object"]:
                continue
            label = obj["name"]
            predictions[label] += 1
            overlaps = [(iou(obj["box"], box), i) for i, (cls, box) in enumerate(targets) if cls == label]
            overlap, index = max(overlaps, default=(0, None))
            if overlap >= .5:
                hits[label] += 1
                targets.pop(index)
    if not timings:
        raise ValueError("No COCO128 train2017 images found")
    print(f"{model}: {len(timings)} images, p50/p95 ms {np.percentile(timings, [50, 95]).round(1)}")
    for label in sorted(actual):
        print(f"  {label}: {hits[label]} matched, {predictions[label]-hits[label]} extra, "
              f"{actual[label]-hits[label]} missed")
    print("Total matched / predictions / labeled:", sum(hits.values()), sum(predictions.values()), sum(actual.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_file")
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    with ZipFile(args.zip_file) as archive:
        for model in args.models:
            evaluate(model, archive)
