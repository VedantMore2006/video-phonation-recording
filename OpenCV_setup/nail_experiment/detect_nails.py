"""Try a pretrained fingernail detector on one hand in a webcam guide box."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from time import monotonic
from urllib.request import urlopen

import numpy as np


WINDOW = "OpenCV Nail Experiment"
MODEL_REVISION = "97c6e33b2e5b2aba8b2c091977194f7e3625fc67"
MODEL_URL = f"https://raw.githubusercontent.com/yelabb/hemolens/{MODEL_REVISION}/web-demo/model/nail_detector.onnx"
MODEL_SHA256 = "06ca5646465270d24fb92729539654d62136215edf433808468748bf7809e696"
INPUT_SIZE = 320
MIN_NAILS = 2
SAMPLE_INTERVAL = 0.25


def model_path():
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    folder = cache / "video-phonation-recording" / "hemolens" / MODEL_REVISION
    model = folder / "nail_detector.onnx"
    if model.is_file():
        return model
    folder.mkdir(parents=True, exist_ok=True)
    print("Downloading the HemoLens nail detector (11.6 MB).", flush=True)
    with NamedTemporaryFile(dir=folder, delete=False) as output:
        partial = Path(output.name)
        try:
            with urlopen(MODEL_URL, timeout=30) as response:
                shutil.copyfileobj(response, output)
            output.close()
            with partial.open("rb") as downloaded:
                if hashlib.file_digest(downloaded, "sha256").hexdigest() != MODEL_SHA256:
                    raise RuntimeError("The downloaded nail model did not match its expected checksum.")
            partial.replace(model)
        finally:
            partial.unlink(missing_ok=True)
    return model


def detect_nails(cv2, net, image, threshold):
    height, width = image.shape[:2]
    scale = INPUT_SIZE / max(width, height)
    scaled_width = max(1, round(width * scale))
    scaled_height = max(1, round(height * scale))
    offset_x = (INPUT_SIZE - scaled_width) // 2
    offset_y = (INPUT_SIZE - scaled_height) // 2
    padded = np.full((INPUT_SIZE, INPUT_SIZE, 3), 128, dtype=np.uint8)
    padded[offset_y:offset_y + scaled_height, offset_x:offset_x + scaled_width] = cv2.resize(
        image, (scaled_width, scaled_height),
    )
    net.setInput(cv2.dnn.blobFromImage(padded, 1 / 255, swapRB=True))
    rows = net.forward()[0].T
    boxes, scores = [], []
    nail_rows = rows[(rows[:, 4] >= threshold) & (rows[:, 4] >= rows[:, 5])]
    for center_x, center_y, box_width, box_height, score, _ in nail_rows:
        left = max(0, round((center_x - box_width / 2 - offset_x) / scale))
        top = max(0, round((center_y - box_height / 2 - offset_y) / scale))
        right = min(width, round((center_x + box_width / 2 - offset_x) / scale))
        bottom = min(height, round((center_y + box_height / 2 - offset_y) / scale))
        if right > left and bottom > top:
            boxes.append((left, top, right - left, bottom - top))
            scores.append(float(score))
    kept = cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.45)
    return [(boxes[index], scores[index]) for index in np.asarray(kept).reshape(-1)]


def show_preview(cv2, camera, net, threshold, worker):
    can_check_window = getattr(cv2, "currentUIFramework", lambda: "")() != "WAYLAND"
    swaymsg = shutil.which("swaymsg") if os.environ.get("SWAYSOCK") else None
    float_attempts = 10 if swaymsg else 0
    next_sample = 0.0
    pending = None
    detections = []
    while True:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("Could not read a frame from the webcam.")
        height, width = frame.shape[:2]
        side = round(0.85 * min(width, height))
        left, top = (width - side) // 2, (height - side) // 2
        if pending is not None and pending.done():
            detections = pending.result()
            pending = None
        now = monotonic()
        if pending is None and now >= next_sample:
            next_sample = now + SAMPLE_INTERVAL
            crop = frame[top:top + side, left:left + side].copy()
            pending = worker.submit(detect_nails, cv2, net, crop, threshold)

        green = (110, 232, 120)
        passed = len(detections) >= MIN_NAILS
        guide = green if passed else (200, 200, 200)
        cv2.rectangle(frame, (left, top), (left + side, top + side), guide, 2)
        for (x, y, nail_width, nail_height), score in detections:
            x += left
            y += top
            cv2.rectangle(frame, (x, y), (x + nail_width, y + nail_height), green, 2)
            cv2.putText(frame, f"{score:.2f}", (x, max(12, y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, green, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (8, 8), (360, 65), (23, 23, 23), -1)
        label = f"Nails visible ({len(detections)})" if passed else f"Nails found: {len(detections)} / {MIN_NAILS}"
        cv2.putText(frame, label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, guide, 1, cv2.LINE_AA)
        cv2.putText(frame, "Show the back of one hand in the box", (16, 53),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.imshow(WINDOW, frame)
        if cv2.waitKey(1) & 0xff in (ord("q"), ord("Q"), 27):
            return
        if float_attempts:
            rule = (
                f'[pid={os.getpid()} title="^{WINDOW}$"] floating enable, '
                "resize set 800 px 600 px, move position center"
            )
            result = subprocess.run([swaymsg, "-q", rule], capture_output=True)
            float_attempts = float_attempts - 1 if result.returncode else 0
        if can_check_window:
            try:
                if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return
            except cv2.error as exc:
                if exc.code != cv2.Error.StsNullPtr:
                    raise
                return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="/dev/video0", help="Linux webcam device path")
    parser.add_argument("--image", type=Path, help="Print nail scores for a local still image")
    parser.add_argument("--threshold", type=float, default=0.35, help="Minimum nail confidence (default: %(default)s)")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    if args.image is None:
        display = os.environ.get("DISPLAY")
        wayland = os.environ.get("WAYLAND_DISPLAY")
        if not (display or wayland):
            parser.error("The webcam preview requires a desktop display. Use --image to test a still image.")
        platform = os.environ.get("QT_QPA_PLATFORM")
        if display and wayland and platform in (None, "", "wayland", "wayland-egl"):
            os.environ["QT_QPA_PLATFORM"] = f"{platform or 'wayland'};xcb"

    import cv2

    cv2.setNumThreads(1)
    try:
        net = cv2.dnn.readNetFromONNX(str(model_path()))
        if args.image is not None:
            image = cv2.imread(str(args.image))
            if image is None:
                raise RuntimeError(f"Could not read image {args.image}.")
            detections = detect_nails(cv2, net, image, args.threshold)
            print(f"Nails found: {len(detections)}")
            for box, score in detections:
                print(f"{score:.2f} {box}")
            return

        camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
        try:
            if not camera.isOpened():
                raise RuntimeError(f"Could not open webcam {args.camera}.")
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_FPS, 30)
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            try:
                cv2.resizeWindow(WINDOW, 800, 600)
                with ThreadPoolExecutor(max_workers=1) as worker:
                    show_preview(cv2, camera, net, args.threshold, worker)
            finally:
                cv2.destroyAllWindows()
        finally:
            camera.release()
    except KeyboardInterrupt:
        print("\nStopped.")
    except (cv2.error, OSError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
