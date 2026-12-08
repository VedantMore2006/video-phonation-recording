"""Headless Raspberry Pi phonation recording."""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
from time import monotonic, sleep

from audio_capture import AudioCapture, mux_audio


DURATION = 60
DETECTION_INTERVAL = 0.25
STABLE_SECONDS = 1.5
RETRY_SECONDS = 5
WIDTH, HEIGHT = 320, 240
PROMPTS = {
    "nails": "Please show the back of one hand with your fingers extended.",
    "tongue": "Please stick out your tongue toward the camera.",
    "phonation": "After this prompt, say ah steadily for three to four seconds. Pause for one to two seconds, then repeat once.",
}


def dependencies():
    missing = []
    for module in ("cv2", "numpy", "mediapipe", "picamera2"):
        try:
            importlib.import_module(module)
        except (ImportError, OSError) as exc:
            missing.append(f"{module}: {exc}")
    for command in ("ffmpeg", "ffprobe", "espeak-ng", "aplay", "arecord"):
        if not shutil.which(command):
            missing.append(command)
    return missing


def overlap(first, second):
    x, y, w, h = first
    a, b, u, v = second
    intersection = max(0, min(x + w, a + u) - max(x, a))
    intersection *= max(0, min(y + h, b + v) - max(y, b))
    return intersection / (w * h + u * v - intersection)


class VisibilityModel:
    def __init__(self, cv2, path):
        self.cv2 = cv2
        self.network = cv2.dnn.readNetFromONNX(str(path))
        import numpy as np

        self.visible(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))

    def visible(self, rgb):
        blob = self.cv2.dnn.blobFromImage(rgb, 1 / 255, (160, 160))
        self.network.setInput(blob)
        output = self.network.forward().ravel()
        if output.size != 1 or not 0 <= float(output[0]) <= 1:
            raise ValueError("Visibility model must return one probability in [0, 1].")
        return float(output[0]) >= 0.8


class Prompts:
    def __init__(self, directory, speaker, phonation):
        self.files = {}
        self.speaker = speaker
        self.player = None
        self.current = None
        for name, phrase in {**PROMPTS, "phonation": phonation}.items():
            path = Path(directory) / f"{name}.wav"
            subprocess.run(["espeak-ng", "-w", str(path), "--", phrase], check=True)
            self.files[name] = path

    def ready(self):
        if self.player is None:
            return True
        result = self.player.poll()
        if result is None:
            return False
        if result:
            raise RuntimeError(f"Speaker playback failed during {self.current} prompt")
        self.player = None
        return True

    def play(self, name):
        self.current = name
        self.player = subprocess.Popen(["aplay", "-q", "-D", self.speaker, str(self.files[name])])

    def stop(self):
        if self.player and self.player.poll() is None:
            self.player.terminate()
            try:
                self.player.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.player.kill()
                self.player.wait()


def wait_for_face(face_box, require_departure):
    anchor = None
    stable_since = monotonic()
    print("Waiting for a stable face", flush=True)
    while True:
        box = face_box()
        now = monotonic()
        if require_departure:
            require_departure = box is not False
        elif not box:
            anchor = None
        elif anchor is None or overlap(anchor, box) < 0.65:
            anchor, stable_since = box, now
        elif now - stable_since >= STABLE_SECONDS:
            return
        sleep(DETECTION_INTERVAL)


def guide_session(read_frame, models, prompts, started, errors, audio=None):
    deadline = started + DURATION
    events = []
    phase = "nails"
    consecutive = 0
    last_prompt = float("-inf")
    while monotonic() < deadline and not errors:
        if audio and audio.poll() not in (None, 0):
            audio.finish()
        if phase is None:
            if prompts.current == "phonation" and prompts.player is not None and prompts.ready():
                events.append({"event": "phonation_prompt_finished",
                               "seconds": round(monotonic() - started, 3)})
            sleep(min(DETECTION_INTERVAL, max(0, deadline - monotonic())))
            continue
        speaker_ready = prompts.ready()
        if speaker_ready and monotonic() - last_prompt >= RETRY_SECONDS:
            prompts.play(phase)
            last_prompt = monotonic()
            events.append({"event": f"{phase}_prompt", "seconds": round(last_prompt - started, 3)})
            if phase == "phonation":
                phase = None
        if phase in models and last_prompt != float("-inf"):
            consecutive = consecutive + 1 if models[phase].visible(read_frame()) else 0
            now = monotonic()
            if consecutive >= 2 and now < deadline:
                events.append({"event": f"{phase}_visible", "seconds": round(now - started, 3)})
                phase = "tongue" if phase == "nails" else "phonation"
                consecutive = 0
                last_prompt = float("-inf")
        sleep(min(DETECTION_INTERVAL, max(0, deadline - monotonic())))
    return events


def inspect_recording(path):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type:stream_tags=DURATION:format=duration", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(result.stdout)
    # Matroska carries elapsed duration in per-stream tags.
    durations = {}
    for stream in report["streams"]:
        timestamp = stream.get("tags", {}).get("DURATION")
        if timestamp:
            hours, minutes, seconds = map(float, timestamp.split(":"))
            durations[stream["codec_type"]] = hours * 3600 + minutes * 60 + seconds
        else:
            durations[stream["codec_type"]] = None
    return durations


def record(camera, read_frame, models, prompts, args):
    from picamera2.encoders import H264Encoder
    from picamera2.outputs import FfmpegOutput

    session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = args.output / session
    folder.mkdir()
    video = folder / "session.mkv"
    video_only = folder / "video.mkv"
    audio = None
    output = FfmpegOutput(f"-t {DURATION} {video_only}")
    errors = []
    output.error_callback = errors.append
    events = []
    try:
        camera.start_encoder(H264Encoder(bitrate=2_000_000), output, name="main")
        started = monotonic()
        try:
            audio = AudioCapture(folder / "audio.wav", args.microphone, DURATION, args.audio_backend)
            events = guide_session(read_frame, models, prompts, started, errors, audio)
        finally:
            try:
                camera.stop_encoder()
            finally:
                prompts.stop()
        if errors:
            raise RuntimeError(f"Recording failed: {errors[0]}")
        audio.finish()
        audio_offset = audio.started - started + args.audio_offset
        mux_audio(video_only, audio.path, video, audio_offset)
        durations = inspect_recording(video)
        if any(not 59.5 <= (durations.get(kind) or 0) <= 60.5 for kind in ("audio", "video")):
            raise RuntimeError(f"Expected about 60 seconds on both tracks, got {durations}")
        video_only.unlink()
        completed = any(event["event"] == "phonation_prompt_finished" for event in events)
        metadata = {"status": "complete" if completed else "incomplete",
                    "track_seconds": durations, "events": events, "audio_start_offset_seconds": audio_offset}
    except (Exception, KeyboardInterrupt) as exc:
        if audio and audio.poll() is None:
            try:
                audio.finish(interrupted=True)
            except RuntimeError as cleanup_error:
                print(cleanup_error, flush=True)
        (folder / "session.json").write_text(json.dumps(
            {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
             "error": str(exc), "events": events}, indent=2) + "\n")
        raise
    (folder / "session.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {video} ({metadata['status']})", flush=True)


def detector_arguments(parser):
    parser.add_argument("--nails-model", type=Path, help="Optional ONNX override for the nail check")
    parser.add_argument("--tongue-model", type=Path, help="Optional ONNX override for the tongue check")
    parser.add_argument("--hand-task", type=Path, default=Path("models/hand_landmarker.task"))
    parser.add_argument("--face-mesh-task", type=Path, default=Path("models/face_landmarker.task"))


def detector_issues(args):
    paths = (args.face_model, args.nails_model or args.hand_task, args.tongue_model or args.face_mesh_task)
    issues = [f"missing model {model}" for model in paths if not model.is_file()]
    if not args.tongue_model:
        try:
            importlib.import_module("ai_edge_litert.interpreter")
        except (ImportError, OSError) as exc:
            issues.append(f"LiteRT: {exc}")
    return issues


def visibility_models(cv2, args, face_detector, resources):
    from landmark_checks import HandCheck, TongueCheck

    return {
        "nails": VisibilityModel(cv2, args.nails_model) if args.nails_model else HandCheck(args.hand_task, resources),
        "tongue": VisibilityModel(cv2, args.tongue_model) if args.tongue_model else TongueCheck(
            args.face_mesh_task, face_detector),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check imports, tools, and model paths")
    parser.add_argument("--face-model", type=Path, default=Path("models/blaze_face_short_range.tflite"))
    detector_arguments(parser)
    parser.add_argument("--output", type=Path, default=Path("recordings"))
    parser.add_argument("--microphone", default="default", help="Capture device name")
    parser.add_argument("--audio-backend", choices=("alsa", "pulse"), default="alsa")
    parser.add_argument("--speaker", default="default", help="ALSA playback device")
    parser.add_argument("--audio-offset", default=0.0, type=float, help="Audio sync offset in seconds")
    parser.add_argument("--phonation", default=PROMPTS["phonation"], help="Spoken phonation instruction")
    args = parser.parse_args()
    issues = dependencies() + detector_issues(args)
    if issues:
        for issue in issues:
            print(issue)
        return 1
    if args.check:
        print("Required imports, commands, and model files found.")
        return 0
    args.output = args.output.resolve()
    if any(char.isspace() for char in str(args.output)):
        parser.error("--output must have no whitespace")

    import cv2
    import mediapipe as mp
    from picamera2 import Picamera2

    cv2.setNumThreads(1)
    options = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.face_model)))
    args.output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as resources, tempfile.TemporaryDirectory() as directory, \
            mp.tasks.vision.FaceDetector.create_from_options(options) as face_detector, \
            Picamera2() as camera:
        models = visibility_models(cv2, args, face_detector, resources)
        prompts = Prompts(directory, args.speaker, args.phonation)
        camera.configure(camera.create_video_configuration(
            main={"size": (960, 720), "format": "YUV420"},
            lores={"size": (WIDTH, HEIGHT), "format": "YUV420"},
            controls={"FrameRate": 25}, buffer_count=4,
        ))
        camera.start()

        def read_frame():
            pixels = camera.capture_array("lores")[:, :WIDTH]
            return cv2.cvtColor(pixels, cv2.COLOR_YUV2RGB_I420)

        def face_box():
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=read_frame())
            faces = face_detector.detect(image).detections
            if len(faces) != 1:
                return False if not faces else None
            box = faces[0].bounding_box
            return (box.origin_x, box.origin_y, box.width, box.height)

        require_departure = False
        while True:
            wait_for_face(face_box, require_departure)
            record(camera, read_frame, models, prompts, args)
            require_departure = True


def terminate(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
