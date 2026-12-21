"""Temporal confirmation based only on distinct, recent captures."""
from collections import deque


class ObservationWindow:
    def __init__(self, max_gap=1.5):
        self.max_gap = max_gap
        self.clear()

    def clear(self):
        self.previous = None
        self.objects = deque(maxlen=3)
        self.face_key = None
        self.since = None

    def _advance(self, sample):
        if self.previous is not None:
            if sample <= self.previous:
                return False
            if sample - self.previous > self.max_gap:
                self.clear()
        self.previous = sample
        return True

    def confirmed_labels(self, detections, sample):
        if not self._advance(sample):
            return set()
        labels = {item["name"] for item in detections if item["is_cheating_object"]}
        self.objects.append(labels)
        return {label for label in labels if sum(label in row for row in self.objects) >= 2}

    def sustained_face_issue(self, key, sample):
        if not self._advance(sample):
            return False
        if not key or self.face_key != key:
            self.face_key, self.since = key, sample
            return False
        return sample - self.since >= (2.0 if key == "mismatch" else 1.5)
