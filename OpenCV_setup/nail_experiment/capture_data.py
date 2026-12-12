"""Capture labeled guide-box crops for the hand-back / nail classifier."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic


WINDOW = "Nail Data Capture"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"


def guide_box(frame):
    height, width = frame.shape[:2]
    side = round(0.85 * min(width, height))
    left, top = (width - side) // 2, (height - side) // 2
    return left, top, side


def count_images(folder):
    if not folder.exists():
        return 0
    return sum(1 for p in folder.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))


def run_capture(cv2, camera, data_dir, interval):
    can_check_window = getattr(cv2, "currentUIFramework", lambda: "")() != "WAYLAND"
    swaymsg = shutil.which("swaymsg") if os.environ.get("SWAYSOCK") else None
    float_attempts = 10 if swaymsg else 0

    recording = None  # None, "positive", or "negative"
    test_mode = False
    clip_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    next_save = 0.0
    session_counts = {"positive": 0, "negative": 0}

    while True:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("Could not read a frame from the webcam.")

        left, top, side = guide_box(frame)
        crop = frame[top:top + side, left:left + side]

        now = monotonic()
        if recording is not None and now >= next_save:
            next_save = now + interval
            if test_mode:
                out_dir = data_dir / "test_clips" / f"{clip_id}_{recording}"
            else:
                out_dir = data_dir / "train" / recording
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
            cv2.imwrite(str(out_dir / filename), crop)
            session_counts[recording] += 1

        if recording == "positive":
            box_color = (110, 232, 120)
        elif recording == "negative":
            box_color = (90, 90, 240)
        else:
            box_color = (200, 200, 200)

        cv2.rectangle(frame, (left, top), (left + side, top + side), box_color, 2)

        cv2.rectangle(frame, (8, 8), (470, 92), (23, 23, 23), -1)
        split_label = "TEST CLIP" if test_mode else "TRAIN"
        rec_label = f"REC {recording.upper()}" if recording else "IDLE"
        cv2.putText(
            frame,
            f"[{split_label}] {rec_label}  |  pos: {session_counts['positive']}  neg: {session_counts['negative']}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "p: rec pos | n: rec neg | t: toggle test clip | space: snap | q: quit",
            (16, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Saving to: {data_dir.name}/{'test_clips' if test_mode else 'train'}",
            (16, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (170, 170, 170),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow(WINDOW, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            return
        elif key in (ord("p"), ord("P")):
            recording = None if recording == "positive" else "positive"
            next_save = 0.0
        elif key in (ord("n"), ord("N")):
            recording = None if recording == "negative" else "negative"
            next_save = 0.0
        elif key in (ord("t"), ord("T")):
            test_mode = not test_mode
            clip_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        elif key == ord(" "):
            label = recording or "positive"
            out_dir = (
                data_dir / "test_clips" / f"{clip_id}_{label}"
                if test_mode
                else data_dir / "train" / label
            )
            out_dir.mkdir(parents=True, exist_ok=True)
            filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
            cv2.imwrite(str(out_dir / filename), crop)
            session_counts[label] += 1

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
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Output dataset directory")
    parser.add_argument("--interval", type=float, default=0.15, help="Seconds between saved frames when recording")
    args = parser.parse_args()

    display = os.environ.get("DISPLAY")
    wayland = os.environ.get("WAYLAND_DISPLAY")
    if not (display or wayland):
        parser.error("The webcam preview requires a desktop display.")
    platform = os.environ.get("QT_QPA_PLATFORM")
    if display and wayland and platform in (None, "", "wayland", "wayland-egl"):
        os.environ["QT_QPA_PLATFORM"] = f"{platform or 'wayland'};xcb"

    import cv2

    cv2.setNumThreads(1)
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
            run_capture(cv2, camera, args.data_dir, args.interval)
        finally:
            cv2.destroyAllWindows()
    finally:
        camera.release()


if __name__ == "__main__":
    main()
