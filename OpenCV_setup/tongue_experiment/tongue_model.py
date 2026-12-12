"""Load face-lens and read its tongue score using OpenCV DNN."""

import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np


MODEL_REVISION = "d8e2c4cafb5e14a258202d8f5176973d25a244df"
MODEL_URL = f"https://huggingface.co/snakajima/face-lens/resolve/{MODEL_REVISION}/student.onnx"
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def cached_model():
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    folder = cache / "video-phonation-recording" / "face-lens" / MODEL_REVISION
    model = folder / "student.onnx"
    if model.is_file():
        return model
    folder.mkdir(parents=True, exist_ok=True)
    print("Downloading the face-lens model (17 MB) from Hugging Face.", flush=True)
    with NamedTemporaryFile(dir=folder, delete=False) as output:
        partial = Path(output.name)
        try:
            with urlopen(MODEL_URL, timeout=30) as response:
                shutil.copyfileobj(response, output)
            output.close()
            partial.replace(model)
        finally:
            partial.unlink(missing_ok=True)
    return model


def prepare_input(cv2, frame, face_box):
    """Approximate the model's landmark crop using the Haar face rectangle."""
    x, y, width, height = face_box
    side = round(1.7 * max(width, height))
    center_x = x + width / 2
    center_y = y + height / 2 - 0.12 * height
    left = round(center_x - side / 2)
    top = round(center_y - side / 2)
    right, bottom = left + side, top + side
    frame_height, frame_width = frame.shape[:2]
    crop = frame[max(0, top):bottom, max(0, left):right]
    crop = cv2.copyMakeBorder(
        crop, max(0, -top), max(0, bottom - frame_height),
        max(0, -left), max(0, right - frame_width), cv2.BORDER_CONSTANT,
    )
    blob = cv2.dnn.blobFromImage(crop, 1 / 255, (256, 256), swapRB=True)
    blob -= MEAN
    blob /= STD
    return blob


def tongue_score(net, blob):
    net.setInput(blob)
    logits = net.forward("tongue").reshape(2)
    probabilities = np.exp(logits - logits.max())
    return float(probabilities[1] / probabilities.sum())
