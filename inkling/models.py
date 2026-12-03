"""The models Inkling uses, and how to download them: python -m inkling.models

They are not part of this repository. Each comes from its own publisher, under
its own license.
"""

from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

FOLDER = Path(os.environ.get("INKLING_MODELS") or Path(__file__).resolve().parent.parent / "models")

_GOOGLE = "https://storage.googleapis.com/mediapipe-models"
_HF = "https://huggingface.co"

# file name -> (address, SHA-256)
MODELS = {
    "face_landmarker.task": (f"{_GOOGLE}/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
                             "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"),
    "hand_landmarker.task": (f"{_GOOGLE}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
                             "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"),
    "head.tflite": (f"{_GOOGLE}/image_segmenter/selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
                    "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0"),
    "lines.onnx": (f"{_HF}/opencv/edge_detection_dexined/resolve/01a752eb4006688376e576dc24941c54608f6dd0/"
                   "edge_detection_dexined_2024sep.onnx",
                   "a50d01dc8481549c7dedb9eb3e0123b810a016520df75e4669a504609982cdd0"),
    "strands.onnx": (f"{_HF}/rocca/informative-drawings-line-art-onnx/resolve/d38eccbd448cdcd228fb81d708506e5e60b41ccb/model.onnx",
                     "1fef40b8f7126d827e30fbebccf95ae9b0b391795df926bf9366a821bad4f498"),
    "clothes.onnx": (f"{_HF}/mattmdjaga/segformer_b2_clothes/resolve/584abc1e1d260e23c0fc627c5217a09b2b461046/onnx/model.onnx",
                     "a93a8dac171b5c1fcc53632a8bfc180bfd9759ea69a3e207451bb07f76add54f"),
}


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class MissingModels(Exception):
    pass


def missing(folder: Path = FOLDER) -> list[str]:
    return [name for name in MODELS if not (folder / name).exists()]


def download(folder: Path = FOLDER):
    """Fetch whatever is missing or damaged. Nothing is kept unless its checksum matches."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in MODELS.items():
        path = folder / name
        if path.exists() and _sha256(path) == expected:
            continue
        part = path.with_suffix(".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as source, open(part, "wb") as out:
                size, got = int(source.headers.get("Content-Length") or 0), 0
                while chunk := source.read(1 << 20):
                    out.write(chunk)
                    got += len(chunk)
                    if sys.stdout.isatty():
                        print(f"\r  {name}  {got * 100 // max(size, got)}%", end="", flush=True)
            print(f"\r  {name}  done")
            if _sha256(part) != expected:
                raise SystemExit(f"{name} didn't download correctly. Please try again.")
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)


if __name__ == "__main__":
    print("Downloading models (about 200 MB the first time)")
    download()
    print("\nPlease note: the clothing model (clothes.onnx) is licensed by NVIDIA for\n"
          "non-commercial research and evaluation only. See MODELS.md.\n")
