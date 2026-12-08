"""Preview and test the phonation recorder on a desktop webcam."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from time import monotonic

import cv2
import mediapipe as mp

from audio_capture import AudioCapture, mux_audio
from recorder import (
    DETECTION_INTERVAL, DURATION, HEIGHT, RETRY_SECONDS, STABLE_SECONDS, WIDTH,
    PROMPTS, Prompts, detector_arguments, detector_issues, overlap, visibility_models,
)


WINDOW = "Phonation recorder"
STAGES = ("nails", "tongue", "phonation")
LABELS = {
    "nails": "Show the back of one hand with fingers extended.",
    "tongue": "Stick out your tongue toward the camera.",
    "phonation": "Say ah for 3-4 seconds. Pause 1-2 seconds, then repeat once.",
}


class DesktopRecording:
    fps = 25

    def __init__(self, frame, args):
        self.folder = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        self.folder.mkdir(parents=True)
        self.video = self.folder / "video.mp4"
        self.audio = self.folder / "audio.wav"
        self.events = []
        self.frames = 0
        self.previous = frame
        height, width = frame.shape[:2]
        self.writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"),
                                      self.fps, (width, height))
        if not self.writer.isOpened():
            self.writer.release()
            raise RuntimeError("Could not open video writer")
        self.started = monotonic()
        try:
            self.mic = None if args.video_only else AudioCapture(
                self.audio, args.microphone, DURATION, args.audio_backend)
        except OSError:
            self.writer.release()
            raise

    def write(self, frame, elapsed):
        # Resample camera frames onto an elapsed-time grid for steady playback.
        frame_index = min(round(elapsed * self.fps), DURATION * self.fps - 1)
        while self.frames < frame_index:
            self.writer.write(self.previous)
            self.frames += 1
        self.previous = frame
        if self.frames == frame_index:
            self.writer.write(frame)
            self.frames += 1

    def finish(self, status):
        self.writer.release()
        try:
            if self.mic:
                self.mic.finish(interrupted=status == "interrupted")
                if self.audio.is_file() and self.frames:
                    mux_audio(self.video, self.audio, self.folder / "session.mkv",
                              self.mic.started - self.started)
                    self.video.unlink()
        except (OSError, RuntimeError, subprocess.SubprocessError):
            status = "error"
            raise
        finally:
            (self.folder / "session.json").write_text(json.dumps({
                "status": status, "events": self.events,
                "video_seconds": self.frames / self.fps, "audio_requested": self.mic is not None,
                "audio_start_offset_seconds": self.mic.started - self.started if self.mic else None,
            }, indent=2) + "\n")
            print(f"{status.capitalize()}: {self.folder}", flush=True)


def overlay(frame, lines, box, fingertips=()):
    height, width = frame.shape[:2]
    view = cv2.resize(frame, (max(800, width), round(height * max(800, width) / width)))
    if box:
        x, y, w, h = box
        scale_x, scale_y = view.shape[1] / WIDTH, view.shape[0] / HEIGHT
        cv2.rectangle(view, (round(x * scale_x), round(y * scale_y)),
                      (round((x + w) * scale_x), round((y + h) * scale_y)), (95, 220, 120), 2)
    for x, y in fingertips:
        if 0 < x < 1 and 0 < y < 1:
            cv2.circle(view, (round(x * view.shape[1]), round(y * view.shape[0])),
                       5, (95, 220, 120), -1)
    cv2.rectangle(view, (0, 0), (view.shape[1], 33 * len(lines) + 8), (22, 25, 25), -1)
    for row, line in enumerate(lines):
        cv2.putText(view, line, (12, 27 + row * 33), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (245, 245, 245), 1, cv2.LINE_AA)
    return view


def preview(camera, detector, models, prompts, args):
    recording = None
    next_detection = 0
    anchor = box = None
    stable_since = 0
    clear_frame = False
    notice = ""
    key = -1
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Could not read a frame from the webcam")
            fingertips = ()
            now = monotonic()
            sample = now >= next_detection
            if sample:
                next_detection = now + DETECTION_INTERVAL
            if sample and recording is None:
                rgb = cv2.cvtColor(cv2.resize(frame, (WIDTH, HEIGHT)), cv2.COLOR_BGR2RGB)
                faces = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).detections
                box = None
                if len(faces) == 1:
                    bounds = faces[0].bounding_box
                    box = (bounds.origin_x, bounds.origin_y, bounds.width, bounds.height)
                if clear_frame:
                    clear_frame = bool(faces)
                elif not box:
                    anchor = None
                elif anchor is None or overlap(anchor, box) < 0.65:
                    anchor, stable_since = box, now
                elif now - stable_since >= STABLE_SECONDS:
                    recording = DesktopRecording(frame, args)
                    recording.events.append({"event": "face_detected", "seconds": 0})
                    stage, consecutive, last_prompt = 0, 0, None
                    phonation_finished = False
                    notice = ""
            if recording:
                elapsed = monotonic() - recording.started
                recording.write(frame, elapsed)
                if recording.mic and recording.mic.poll() not in (None, 0):
                    raise RuntimeError("Microphone capture failed. Use --video-only to test without it.")
                if elapsed >= DURATION:
                    status = "complete" if phonation_finished else "incomplete"
                    prompts.stop()
                    finished, recording = recording, None
                    finished.finish(status)
                    notice = f"Saved {status} session."
                    clear_frame, anchor = True, None
                else:
                    phase = STAGES[stage]
                    speaker_ready = prompts.ready()
                    if stage == 2 and last_prompt is not None and speaker_ready:
                        if not phonation_finished:
                            recording.events.append({"event": "phonation_prompt_finished",
                                                     "seconds": round(elapsed, 3)})
                            phonation_finished = True
                    prompt_due = last_prompt is None or (stage < 2 and elapsed - last_prompt >= RETRY_SECONDS)
                    if speaker_ready and prompt_due:
                        prompts.play(phase)
                        recording.events.append({"event": f"{phase}_prompt", "seconds": round(elapsed, 3)})
                        last_prompt = elapsed
                    lines = [f"Face detected   |   Recording {elapsed:04.1f} / {DURATION}s",
                             f"{stage + 1}. {LABELS[phase]}"]
                    if args.manual and stage < 2:
                        lines.append("Test mode   |   SPACE confirms this check   |   Q quits")
                    else:
                        lines.append("Q quits")
                    passed = args.manual and key == ord(" ")
                    if sample and stage < 2 and models and last_prompt is not None:
                        if phase == "nails":
                            height, width = frame.shape[:2]
                            scale = min(1, 640 / max(width, height))
                            check_frame = cv2.resize(frame, (round(width * scale), round(height * scale)),
                                                     interpolation=cv2.INTER_AREA) if scale < 1 else frame
                        else:
                            check_frame = cv2.resize(frame, (WIDTH, HEIGHT))
                        rgb = cv2.cvtColor(check_frame, cv2.COLOR_BGR2RGB)
                        consecutive = consecutive + 1 if models[phase].visible(rgb) else 0
                        passed = consecutive >= 2
                    if phase == "nails" and last_prompt is not None:
                        feedback = getattr(models.get(phase), "feedback", None)
                        if feedback:
                            lines.insert(2, feedback)
                            fingertips = models[phase].fingertips
                    if stage < 2 and last_prompt is not None and passed:
                        method = "manual" if args.manual else "model"
                        recording.events.append({"event": f"{phase}_confirmed", "method": method,
                                                 "seconds": round(monotonic() - recording.started, 3)})
                        stage += 1
                        consecutive, last_prompt = 0, None
            if recording is None:
                instruction = "Step out of frame to reset." if clear_frame else "Look at the camera and hold still."
                lines = [instruction, notice or "Waiting to record", "Q quits"]
            cv2.imshow(WINDOW, overlay(frame, lines, box if recording is None else None, fingertips))
            key = cv2.waitKey(1) & 0xff
            if key in (ord("q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        try:
            prompts.stop()
        finally:
            if recording:
                recording.finish("interrupted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--face-model", type=Path, default=Path("models/blaze_face_short_range.tflite"))
    detector_arguments(parser)
    parser.add_argument("--output", type=Path, default=Path("recordings/desktop"))
    parser.add_argument("--manual", action="store_true", help="Confirm nails and tongue with Space")
    parser.add_argument("--video-only", action="store_true", help="Skip microphone capture")
    parser.add_argument("--audio-backend", choices=("pulse", "alsa"), default="alsa")
    parser.add_argument("--microphone", default="default", help="FFmpeg input device")
    parser.add_argument("--speaker", default="default", help="ALSA playback device (see aplay -L)")
    parser.add_argument("--speaker-test", action="store_true", help="Play a prompt without opening the camera")
    args = parser.parse_args()
    missing = [name for name in ("espeak-ng", "aplay") if not shutil.which(name)]
    if missing:
        parser.error(f"missing speaker commands: {', '.join(missing)}")
    if args.speaker_test:
        with tempfile.TemporaryDirectory() as directory:
            prompts = Prompts(directory, args.speaker, PROMPTS["phonation"])
            try:
                prompts.play("nails")
                prompts.player.wait()
                prompts.ready()
            finally:
                prompts.stop()
        return
    if not args.manual:
        issues = detector_issues(args)
        if issues:
            parser.error("; ".join(issues))
    elif not args.face_model.is_file():
        parser.error(f"missing model {args.face_model}")
    cv2.setNumThreads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.face_model)))
    if (cv2.currentUIFramework() == "QT" and os.environ.get("DISPLAY")
            and (os.environ.get("QT_QPA_PLATFORM") in ("wayland", "wayland-egl")
                 or (not os.environ.get("QT_QPA_PLATFORM") and os.environ.get("WAYLAND_DISPLAY")))):
        os.environ["QT_QPA_PLATFORM"] = "xcb"
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {args.camera}")
        with ExitStack() as resources, tempfile.TemporaryDirectory() as directory, \
                mp.tasks.vision.FaceDetector.create_from_options(options) as detector:
            prompts = Prompts(directory, args.speaker, PROMPTS["phonation"])
            models = {} if args.manual else visibility_models(cv2, args, detector, resources)
            preview(camera, detector, models, prompts, args)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, OSError, subprocess.SubprocessError) as error:
        raise SystemExit(str(error))
