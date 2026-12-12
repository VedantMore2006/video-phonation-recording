"""Live webcam preview using the trained HOG + Linear SVM hand-back / nail classifier."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

import cv2
import numpy as np

from test_rule_fingertips import find_fingertip_boxes


WINDOW = "OpenCV Nail HOG+SVM"
WIN_SIZE = (128, 128)
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "hog_svm_nails.yml"


def create_hog():
    return cv2.HOGDescriptor(
        _winSize=WIN_SIZE,
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )


def show_preview(camera, svm, hog):
    can_check_window = getattr(cv2, "currentUIFramework", lambda: "")() != "WAYLAND"
    swaymsg = shutil.which("swaymsg") if os.environ.get("SWAYSOCK") else None
    float_attempts = 10 if swaymsg else 0

    fps = 0.0
    last_time = monotonic()

    while True:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("Could not read a frame from the webcam.")

        now = monotonic()
        dt = now - last_time
        last_time = now
        if dt > 0:
            fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

        height, width = frame.shape[:2]
        side = round(0.85 * min(width, height))
        left, top = (width - side) // 2, (height - side) // 2
        crop = frame[top:top + side, left:left + side]

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(gray, WIN_SIZE, interpolation=cv2.INTER_AREA)
        feat = hog.compute(resized).reshape(1, -1).astype(np.float32)
        _, pred = svm.predict(feat)
        passed = int(pred[0, 0]) == 1

        green = (110, 232, 120)
        guide = green if passed else (200, 200, 200)
        cv2.rectangle(frame, (left, top), (left + side, top + side), guide, 2)
        if passed:
            for fx, fy, fw, fh in find_fingertip_boxes(crop):
                cv2.rectangle(frame, (left + fx, top + fy), (left + fx + fw, top + fy + fh), green, 2)

        cv2.rectangle(frame, (8, 8), (380, 68), (23, 23, 23), -1)
        label = f"Back of hand + nails ({fps:.1f} FPS)" if passed else f"Waiting for hand ({fps:.1f} FPS)"
        cv2.putText(frame, label, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.58, guide, 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            "Show the back of one hand in the box",
            (16, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(WINDOW, frame)
        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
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
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Trained OpenCV SVM .yml path")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    display = os.environ.get("DISPLAY")
    wayland = os.environ.get("WAYLAND_DISPLAY")
    if not (display or wayland):
        parser.error("The webcam preview requires a desktop display.")
    platform = os.environ.get("QT_QPA_PLATFORM")
    if display and wayland and platform in (None, "", "wayland", "wayland-egl"):
        os.environ["QT_QPA_PLATFORM"] = f"{platform or 'wayland'};xcb"

    cv2.setNumThreads(1)
    svm = cv2.ml.SVM_load(str(args.model))
    hog = create_hog()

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
            show_preview(camera, svm, hog)
        finally:
            cv2.destroyAllWindows()
    finally:
        camera.release()


if __name__ == "__main__":
    main()
