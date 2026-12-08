"""Download the official MediaPipe task bundles to the project."""
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile


ROOT = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "hand_landmarker": "hand_landmarks_detector.tflite",
    "face_landmarker": "face_landmarks_detector.tflite",
}


def main():
    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)
    for task, member in MODELS.items():
        path = folder / f"{task}.task"
        if path.is_file():
            with ZipFile(path) as bundle:
                bundle.getinfo(member)
            print(f"Found {path.name}")
            continue
        url = f"{ROOT}/{task}/{task}/float16/1/{task}.task"
        with NamedTemporaryFile(dir=folder) as download:
            with urlopen(url, timeout=30) as response:
                copyfileobj(response, download)
            download.flush()
            with ZipFile(download.name) as bundle:
                bundle.getinfo(member)
            with open(download.name, "rb") as source, path.open("xb") as destination:
                copyfileobj(source, destination)
        print(f"Downloaded {path.name}")


if __name__ == "__main__":
    main()
