"""Fetch pinned public weights, or locally export the official Ultralytics checkpoint."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
ZOO = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
ONNX = "https://huggingface.co/besit/yolo-onnx/resolve/a1aeb3042b111ffc6b3335aba96f55b83c66cb8e/"
RELEASE = "https://github.com/ultralytics/assets/releases/download/v8.4.0/"
FACE = [
    (ZOO + "face_detection_yunet/face_detection_yunet_2023mar.onnx",
     "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    (ZOO + "face_recognition_sface/face_recognition_sface_2021dec.onnx",
     "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
]
EXPORTS = {"s": "5f19621d5473aff7d74eb7930853afb2fbd9510d42194ceb0b142c418de9f954",
           "n": "05a95081a48eabb41e8b7bcf4078f9ca4694fc080393417551203ad66e30569e"}
CHECKPOINTS = {"s": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
               "n": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"}


def fetch(url, digest, folder=MODELS):
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / url.rsplit("/", 1)[-1]
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected hash for {path}. Move it aside before reinstalling.")
        print("Verified", path.name)
        return path
    print("Downloading", path.name, flush=True)
    with NamedTemporaryFile(dir=folder, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        with urlopen(url, timeout=120) as source, temp_path.open("wb") as target:
            shutil.copyfileobj(source, target)
        if hashlib.sha256(temp_path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Download failed verification: {path.name}")
        temp_path.replace(path)
        return path
    finally:
        temp_path.unlink(missing_ok=True)


def export(size):
    cache = ROOT / ".cache"
    checkpoint = fetch(RELEASE + f"yolo26{size}.pt", CHECKPOINTS[size], cache)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(cache))
    os.environ.setdefault("MPLCONFIGDIR", str(cache / "mpl"))
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO
    result = YOLO(str(checkpoint)).export(format="onnx", imgsz=640, opset=18, simplify=False,
                                          dynamic=False, end2end=True, device="cpu")
    print("Local export ready. Set PROCTOR_YOLO_MODEL to", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", default="s", choices=["s", "n"])
    parser.add_argument("--export", action="store_true", help="Use official .pt instead of pre-exported YOLO")
    args = parser.parse_args()
    for url, sha in FACE:
        fetch(url, sha)
    if args.export:
        export(args.size)
    else:
        fetch(ONNX + f"yolo26{args.size}.onnx", EXPORTS[args.size])
