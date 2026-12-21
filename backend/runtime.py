"""Local session files shared with the isolated capture worker."""
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

BASE = Path(__file__).resolve().parent.parent
ROOT = Path(os.environ["PROCTOR_REPORT_ROOT"]).resolve() if "PROCTOR_REPORT_ROOT" in os.environ else BASE / "reports" / "web"
ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}")
SID = re.compile(r"[0-9a-f]{32}")
IMAGE = re.compile(r"[A-Za-z0-9_-]{1,120}\.jpg")
LOG = re.compile(r"^\[([^\]]+)\] ([A-Z0-9_]+): (.*)$")
SIGNALS = ("gaze", "objects", "identity", "liveness", "audio")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic(path, data):
    mode = "wb" if isinstance(data, bytes) else "w"
    with NamedTemporaryFile(mode, dir=path.parent, delete=False,
                            **({} if mode == "wb" else {"encoding": "utf-8"})) as file:
        tmp = Path(file.name)
        try:
            file.write(data)
            file.flush()
            file.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def save(path, value):
    atomic(path, json.dumps(value, ensure_ascii=False, allow_nan=False))


def load(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def category(code):
    key = code.split("_")[0]
    return {"EYE": "gaze", "OBJECT": "objects", "FACE": "identity",
            "LIVENESS": "liveness", "AUDIO": "audio"}.get(key, "system")


def event_rows(folder):
    if not (folder / "log.txt").is_file():
        return []
    rows = []
    with (folder / "log.txt").open(encoding="utf-8", errors="replace") as file:
        for line in file:
            match = LOG.fullmatch(line.rstrip("\r\n"))
            if not match:
                continue
            when, code, text = match.groups()
            text, _, image_hint = text.partition(" | Screenshot: ")
            image = image_hint.replace("\\", "/").rsplit("/", 1)[-1]
            if not IMAGE.fullmatch(image) or not (folder / "screenshots" / image).is_file():
                image = None
            severity = "warning" if code.endswith("_WARNING") else (
                "error" if code.endswith("_ERROR") else "info")
            rows.append(dict(time=when, code=code, message=text, severity=severity,
                             category=category(code), image=image))
    return rows
