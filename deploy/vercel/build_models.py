"""Fetch the pinned browser model assets into the hosted bundle.

Run during deployment, never in response to a visitor request. No participant
photo, frame, audio, or data is handled by this script or directory.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import sleep
from urllib.request import Request, urlopen

PUBLIC = Path(__file__).resolve().parent / "model_assets" / "v1"
SOURCES = {
    "ort": "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/",
    "face": "https://cdn.jsdelivr.net/npm/@vladmandic/face-api@1.7.15/",
    "tf": "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs-backend-wasm@4.22.0/dist/",
    "yolo": "https://huggingface.co/besit/yolo-onnx/resolve/a1aeb3042b111ffc6b3335aba96f55b83c66cb8e/",
}

NOTICES = {
    "notices/ort.txt": "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/LICENSE",
    "notices/ort-third-party.txt": "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.23.2/ThirdPartyNotices.txt",
    "notices/tf.txt": "https://raw.githubusercontent.com/tensorflow/tfjs/tfjs-v4.22.0/LICENSE",
    "notices/yolo.txt": "https://raw.githubusercontent.com/ultralytics/ultralytics/v8.4.64/LICENSE",
}

# Bump the public path version when changing any asset.
ASSETS = {
    "notices/ort-third-party.txt": (326866, "e9e90971a8e75a9a8ac0c6412e29c1202d079998389915aa485f46c816c3b4cc"),
    "notices/ort.txt": (1073, "2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c"),
    "notices/tf.txt": (11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
    "notices/yolo.txt": (34523, "0d96a4ff68ad6d4b6f1f30f713b18d5184912ba8dd389f86aa7710db079abcb0"),
    "face/LICENSE": (1067, "9a3442b79acaf4fbc7c2e07b7e2d8f84af9bb3871bf08a69d80304ab00640e9a"),
    "face/dist/face-api.js": (1333943, "0160f7af3a8c78cece45c7ecc765383bad74becfd438bb787cdd627b2d6f2cf6"),
    "face/model/face_landmark_68_model-weights_manifest.json": (8485, "ca4886639f86e99b39fed0c155f81b63317225773bd9616716e887b0153389c9"),
    "face/model/face_landmark_68_model.bin": (356840, "4611ef65c87d836d03d684b30eec4d195d8b219fa1dd58fc58945831c6b9299b"),
    "face/model/face_recognition_model-weights_manifest.json": (19615, "cbaffa501b0b9275a12b63357a6843e7e30c054e1c9151e1a5f879b26e32986b"),
    "face/model/face_recognition_model.bin": (6444032, "b413e420d6840b2775fba32008db6f3cddb07d485967fb42cfcf379c16a8c589"),
    "face/model/ssd_mobilenetv1_model-weights_manifest.json": (28233, "888f744dffbc84f5f060d1f8427d9742341943a2dfaaf9205d10029b7e7a2955"),
    "face/model/ssd_mobilenetv1_model.bin": (5616957, "2835640602d53718aa6ae9a42896327eaa21beefed056c218d32ca7d79e1e2f8"),
    "ort/ort-wasm-simd-threaded.mjs": (20321, "90a557d15c02bac4504d95b67f431d8594635ed2a0a62a7f2cd83d090ff91d3e"),
    "ort/ort-wasm-simd-threaded.wasm": (11905541, "45eaee27761ad883742a8d4b8fce1538d60ce43b51adf1726fafccc59b8c1a15"),
    "ort/ort.wasm.min.mjs": (49856, "69751720f611e37d1ce2fa3c6ebaa80f949014752636c5f8887a63d40feadcc7"),
    "tf/tfjs-backend-wasm-simd.wasm": (424594, "77ebb28a6d34f371dbbf2086b7f2de8994acd8ea5a3cf1fa24d2c26c840cac7b"),
    "tf/tfjs-backend-wasm.wasm": (311123, "70a5d516060464e5269f01c74bac1772d6b8ab6cb612acf16b5cdaf61f78d892"),
    "yolo/yolo26n.onnx": (9941957, "05a95081a48eabb41e8b7bcf4078f9ca4694fc080393417551203ad66e30569e"),
    "yolo/yolo26s.onnx": (38291130, "5f19621d5473aff7d74eb7930853afb2fbd9510d42194ceb0b142c418de9f954"),
}


def verified(data, size, digest):
    return len(data) == size and sha256(data).hexdigest() == digest


def fetch(asset):
    name, (size, digest) = asset
    dest = PUBLIC / name
    if dest.is_file() and verified(dest.read_bytes(), size, digest):
        return
    group, source = name.split("/", 1)
    url = NOTICES[name] if name in NOTICES else SOURCES[group] + source
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "ExamMonitor/1.0"}), timeout=35) as reply:
                data = reply.read(size + 1)
                if not verified(data, size, digest):
                    raise ValueError(f"Unexpected length or digest for {name}")
            break
        except (OSError, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not prepare browser asset {name}") from exc
            sleep(1 << attempt)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".tmp")
    partial.write_bytes(data)
    partial.replace(dest)
    print(f"Prepared {name}", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, ASSETS.items()))
