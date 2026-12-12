"""Try face-lens tongue-out detection in a separate OpenCV webcam preview."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess
from time import monotonic

from tongue_model import cached_model, prepare_input, tongue_score


WIDTH, HEIGHT = 320, 240
DETECTION_INTERVAL = 0.25
PREVIEW_DETECTION_INTERVAL = 0.08
CASCADE_NAME = "haarcascade_frontalface_default.xml"
SYSTEM_CASCADE = Path("/usr/share/opencv4/haarcascades") / CASCADE_NAME
PREVIEW_WINDOW = "OpenCV Tongue Experiment"
PREVIEW_WIDTH, PREVIEW_HEIGHT = 800, 600
PREVIEW_CAPTURE_WIDTH, PREVIEW_CAPTURE_HEIGHT, PREVIEW_FPS = 640, 480, 30
TONGUE_INTERVAL = 0.25


def default_cascade(cv2):
    if SYSTEM_CASCADE.is_file():
        return SYSTEM_CASCADE
    if hasattr(cv2, "data"):
        return Path(cv2.data.haarcascades) / CASCADE_NAME
    return SYSTEM_CASCADE


def detect_faces(cv2, cascade, frame):
    height, width = frame.shape[:2]
    scale = min(WIDTH / width, HEIGHT / height, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    faces = cascade.detectMultiScale(
        cv2.equalizeHist(gray), scaleFactor=1.2, minNeighbors=5, minSize=(40, 40),
    )
    return [tuple(round(value / scale) for value in face) for face in faces]


def draw_preview(cv2, frame, faces, fps, tongue, tongue_detected):
    green = (110, 232, 120)
    for x, y, width, height in faces:
        cv2.rectangle(frame, (x, y), (x + width, y + height), green, 2)
    cv2.rectangle(frame, (8, 8), (290, 87), (23, 23, 23), -1)
    cv2.putText(frame, "Face detected" if faces else "No face detected", (16, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, green if faces else (235, 235, 235), 1, cv2.LINE_AA)
    fps_label = f"Preview FPS: {fps:.1f}" if fps is not None else "Preview FPS: ..."
    cv2.putText(frame, fps_label, (16, 53),
                cv2.FONT_HERSHEY_SIMPLEX, 0.53, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(frame, tongue, (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.53,
                green if tongue_detected else (235, 235, 235), 1, cv2.LINE_AA)
    cv2.imshow(PREVIEW_WINDOW, frame)


def watch_camera(cv2, camera, cascade, net, threshold, worker, preview):
    controls = "Press Q or Esc in the preview, or Ctrl+C in the terminal." if preview else "Press Ctrl+C to stop."
    print(f"Waiting for a face. {controls}", flush=True)
    can_check_window = preview and getattr(cv2, "currentUIFramework", lambda: "")() != "WAYLAND"
    swaymsg = shutil.which("swaymsg") if preview and os.environ.get("SWAYSOCK") else None
    float_attempts = 10 if swaymsg else 0
    next_detection = 0.0
    interval = PREVIEW_DETECTION_INTERVAL if preview else DETECTION_INTERVAL
    faces = []
    fps = None
    frames_drawn = 0
    fps_started = None
    pending = None
    discard_pending = False
    next_tongue = 0.0
    score = None
    while camera.grab():
        now = monotonic()
        detect_now = now >= next_detection
        if not preview and not detect_now:
            continue
        ok, frame = camera.retrieve()
        if not ok or frame is None:
            raise RuntimeError("Could not decode a frame from the camera.")

        if detect_now:
            next_detection = now + interval
            had_face = bool(faces)
            faces = detect_faces(cv2, cascade, frame)
            if bool(faces) != had_face:
                print("Face detected" if faces else "Face lost", flush=True)
        if len(faces) != 1:
            score = None
            discard_pending = True
        if pending is not None and pending.done():
            result = pending.result()
            pending = None
            if not discard_pending:
                score = result
                if not preview:
                    label = "Tongue out" if score >= threshold else "Tongue inside"
                    print(f"{label} | score {score:.2f}", flush=True)
        if len(faces) == 1 and pending is None and now >= next_tongue:
            next_tongue = now + TONGUE_INTERVAL
            discard_pending = False
            pending = worker.submit(tongue_score, net, prepare_input(cv2, frame, faces[0]))
        if preview:
            if fps_started is None:
                fps_started = now
            elapsed = now - fps_started
            if elapsed >= 0.5:
                fps = frames_drawn / elapsed
                fps_started = now
                frames_drawn = 0
            tongue = "Show one face" if len(faces) != 1 else "Checking tongue..."
            tongue_detected = score is not None and score >= threshold
            if score is not None:
                label = "Tongue out" if tongue_detected else "Tongue inside"
                tongue = f"{label}  |  Score {score:.2f}"
            draw_preview(cv2, frame, faces, fps, tongue, tongue_detected)
            key = cv2.waitKey(1) & 0xff
            frames_drawn += 1
            if key in (ord("q"), ord("Q"), 27):
                return
            if float_attempts:
                # The compositor may not have mapped the window on its first frame.
                window_rule = (
                    f'[pid={os.getpid()} title="^{PREVIEW_WINDOW}$"] floating enable, '
                    f"resize set {PREVIEW_WIDTH} px {PREVIEW_HEIGHT} px, move position center"
                )
                result = subprocess.run(
                    [swaymsg, "-q", window_rule],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                float_attempts = float_attempts - 1 if result.returncode else 0
            if can_check_window:
                try:
                    visible = cv2.getWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_VISIBLE)
                except cv2.error as exc:
                    # Qt can destroy the window during waitKey.
                    if exc.code != cv2.Error.StsNullPtr:
                        raise
                    return
                if visible < 1:
                    return
    raise RuntimeError("Could not read a frame from the camera.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="/dev/video0", help="V4L2 webcam device path")
    parser.add_argument("--cascade", type=Path, help="Override the OpenCV frontal-face cascade XML")
    parser.add_argument("--threshold", type=float, default=0.8, help="Tongue-out score cutoff (default: %(default)s)")
    display_mode = parser.add_mutually_exclusive_group()
    display_mode.add_argument("--preview", action="store_true", help="Show the webcam feed with face boxes (default)")
    display_mode.add_argument("--headless", dest="preview", action="store_false", help="Run without a preview window")
    parser.set_defaults(preview=True)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("--threshold must be between 0 and 1")

    if args.preview:
        display = os.environ.get("DISPLAY")
        wayland_display = os.environ.get("WAYLAND_DISPLAY")
        if not (display or wayland_display):
            parser.exit(1, "Preview requires a desktop display. Use --headless to run without it.\n")
        platform = os.environ.get("QT_QPA_PLATFORM")
        wayland_session = wayland_display or os.environ.get("XDG_SESSION_TYPE") == "wayland"
        if display and wayland_session and platform in (None, "", "wayland", "wayland-egl"):
            os.environ["QT_QPA_PLATFORM"] = f"{platform or 'wayland'};xcb"

    try:
        import cv2
    except ImportError:
        parser.exit(1, "OpenCV is unavailable. Install python3-opencv and run with /usr/bin/python3.\n")

    cv2.setNumThreads(1)
    cascade_file = args.cascade or default_cascade(cv2)
    if not cascade_file.is_file():
        parser.exit(1, f"Face cascade missing at {cascade_file}. Install opencv-data or use --cascade.\n")
    try:
        cascade = cv2.CascadeClassifier(str(cascade_file))
    except (cv2.error, SystemError):
        parser.exit(1, f"Could not load face cascade {cascade_file}.\n")
    if cascade.empty():
        parser.exit(1, f"Could not load face cascade {cascade_file}.\n")

    try:
        net = cv2.dnn.readNetFromONNX(str(cached_model()))
    except (cv2.error, OSError) as exc:
        parser.exit(1, f"Could not load the face-lens model: {exc}\n")

    camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open the webcam. Check the device path and permissions.")
        width, height, fps = (PREVIEW_CAPTURE_WIDTH, PREVIEW_CAPTURE_HEIGHT, PREVIEW_FPS) if args.preview else (WIDTH, HEIGHT, 10)
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        camera.set(cv2.CAP_PROP_FPS, fps)
        if args.preview:
            cv2.namedWindow(PREVIEW_WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(PREVIEW_WINDOW, PREVIEW_WIDTH, PREVIEW_HEIGHT)
        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                watch_camera(cv2, camera, cascade, net, args.threshold, worker, args.preview)
        finally:
            if args.preview:
                cv2.destroyAllWindows()
    except KeyboardInterrupt:
        print("\nStopped.", flush=True)
    except (cv2.error, RuntimeError) as exc:
        parser.exit(1, f"{args.camera}: {exc}\n")
    finally:
        camera.release()


if __name__ == "__main__":
    main()
