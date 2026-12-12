"""Prototype 1: Guided Face -> Nails -> Tongue -> Phonation MKV recorder with CPU/RAM logging."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import wave
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "OpenCV_setup" / "tongue_experiment"))
sys.path.insert(0, str(ROOT / "OpenCV_setup" / "nail_experiment"))

from detect_nails import MIN_NAILS, detect_nails, model_path as nail_model_path  # noqa: E402
from tongue_model import cached_model as tongue_model_path, prepare_input, tongue_score  # noqa: E402


WINDOW = "Prototype 1: Guided Recorder"
CASCADE_NAME = "haarcascade_frontalface_default.xml"
SYSTEM_CASCADE = Path("/usr/share/opencv4/haarcascades") / CASCADE_NAME

FACE_INTERVAL = 0.20
TONGUE_INTERVAL = 0.30
NAIL_INTERVAL = 0.30

AUDIO_RATE = 48000
AUDIO_CHUNK_SAMPLES = 4800  # 100 ms
VOICE_RMS_DBFS_THRESHOLD = -40.0


def default_cascade(cv2):
    if SYSTEM_CASCADE.is_file():
        return SYSTEM_CASCADE
    if hasattr(cv2, "data"):
        return Path(cv2.data.haarcascades) / CASCADE_NAME
    return SYSTEM_CASCADE


def center_roi_bounds(width, height):
    """Return (x1, y1, x2, y2) for the center 70% width (15% trimmed from each side)."""
    x1 = round(0.15 * width)
    x2 = round(0.85 * width)
    return x1, 0, x2, height


def detect_faces(cv2, cascade, frame):
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = center_roi_bounds(width, height)
    roi = frame[y1:y2, x1:x2]
    rh, rw = roi.shape[:2]
    scale = min(320 / rw, 240 / rh, 1.0)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if scale < 1.0:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    faces = cascade.detectMultiScale(
        cv2.equalizeHist(gray), scaleFactor=1.2, minNeighbors=5, minSize=(40, 40),
    )
    return [(round(fx / scale) + x1, round(fy / scale) + y1, round(fw / scale), round(fh / scale))
            for fx, fy, fw, fh in faces]


class ResourceLogger:
    """Lightweight /proc-based CPU and RAM logger (no external deps)."""

    def __init__(self, interval=2.0):
        self.interval = interval
        self._last_wall = monotonic()
        self._last_cpu = sum(os.times()[:2])
        self._next_log = self._last_wall + interval
        self.page_size = os.sysconf("SC_PAGE_SIZE")

    def ram_mb(self):
        try:
            with open("/proc/self/statm", "r") as f:
                rss_pages = int(f.read().split()[1])
            return (rss_pages * self.page_size) / (1024 * 1024)
        except Exception:
            return 0.0

    def maybe_log(self, stage):
        now = monotonic()
        if now < self._next_log:
            return
        self._next_log = now + self.interval
        cpu_now = sum(os.times()[:2])
        dt_wall = max(now - self._last_wall, 1e-6)
        cpu_pct = ((cpu_now - self._last_cpu) / dt_wall) * 100.0
        self._last_wall = now
        self._last_cpu = cpu_now
        print(f"[DEBUG][PERF][{stage}] CPU: {cpu_pct:.1f}% | RAM: {self.ram_mb():.1f} MB", flush=True)


def discover_microphone(preferred=None):
    """Discover ALSA capture devices from `arecord -l` and test up to 5 candidates."""
    candidates = []
    if preferred:
        candidates.append(preferred)

    try:
        listed = subprocess.run(
            ["arecord", "-l"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=3,
        )
        if listed.returncode == 0:
            usb_devs, other_devs = [], []
            for line in listed.stdout.splitlines():
                m = re.search(r"card (\d+):.*?device (\d+):", line)
                if m:
                    dev = f"plughw:{m.group(1)},{m.group(2)}"
                    if "usb" in line.lower() or int(m.group(1)) > 0:
                        usb_devs.append(dev)
                    else:
                        other_devs.append(dev)
            candidates.extend(usb_devs + other_devs)
    except Exception as exc:
        print(f"[DEBUG][MIC] arecord -l failed: {exc}", flush=True)

    candidates.extend(["default", "plughw:0,0", "plughw:1,0", "plughw:2,0"])
    seen = set()
    candidates = [c for c in candidates if not (c in seen or seen.add(c))][:5]

    print(f"[DEBUG][MIC] Running {len(candidates)} microphone checks...", flush=True)
    for idx, dev in enumerate(candidates, 1):
        cmd = [
            "arecord", "-q", "-D", dev, "-t", "raw",
            "-f", "S16_LE", "-r", str(AUDIO_RATE), "-c", "1", "-d", "1",
        ]
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=3)
            if proc.returncode == 0 and len(proc.stdout) > 0:
                print(f"[DEBUG][MIC] Check {idx}/{len(candidates)} PASSED: '{dev}'", flush=True)
                return dev
            err = proc.stderr.decode(errors="ignore").strip().splitlines()[:1]
            print(f"[DEBUG][MIC] Check {idx}/{len(candidates)} failed: '{dev}' ({err})", flush=True)
        except Exception as exc:
            print(f"[DEBUG][MIC] Check {idx}/{len(candidates)} error: '{dev}' ({exc})", flush=True)

    print("[DEBUG][MIC] No working microphone found. Continuing without voice.", flush=True)
    return None


class VoiceMonitor:
    """Low-CPU, low-RAM background ALSA RMS dBFS + autocorrelation voicing monitor."""

    def __init__(self, device, wav_out=None):
        self.device = device
        self.wav_out = wav_out
        self.dbfs = -100.0
        self.voicing_corr = 0.0
        self.active = False
        self.voiced = False
        self._stop = threading.Event()
        self._proc = None
        self._thread = None

    def start(self):
        cmd = [
            "arecord", "-q", "-D", self.device, "-t", "raw",
            "-f", "S16_LE", "-r", str(AUDIO_RATE), "-c", "1",
        ]
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()
        print(f"[DEBUG][VOICE] Started stream on '{self.device}' @ {AUDIO_RATE} Hz", flush=True)

    @staticmethod
    def _voicing_corr(samples):
        # Downsample 48 kHz -> 12 kHz for ultra-fast 80-350 Hz pitch autocorrelation
        ds = samples[::4]
        ds = ds - np.mean(ds)
        energy = float(np.dot(ds, ds))
        if energy <= 1e-6:
            return 0.0
        n = len(ds)
        best = 0.0
        for lag in range(34, min(151, n // 2)):
            c = float(np.dot(ds[:n - lag], ds[lag:])) / energy
            if c > best:
                best = c
        return best

    def _read_loop(self):
        chunk_bytes = AUDIO_CHUNK_SAMPLES * 2
        wav_file = None
        if self.wav_out:
            wav_file = wave.open(str(self.wav_out), "wb")
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(AUDIO_RATE)
        try:
            while not self._stop.is_set() and self._proc.poll() is None:
                data = self._proc.stdout.read(chunk_bytes)
                if not data:
                    break
                if wav_file:
                    wav_file.writeframes(data)
                samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                if samples.size == 0:
                    continue
                rms = float(np.sqrt(np.mean(samples * samples)))
                dbfs = 20.0 * math.log10(max(rms, 1e-6) / 32768.0)
                corr = self._voicing_corr(samples) if dbfs >= -55.0 else 0.0
                self.dbfs = dbfs
                self.voicing_corr = corr
                was_active = self.active
                self.active = dbfs >= VOICE_RMS_DBFS_THRESHOLD
                self.voiced = self.active and (corr >= 0.45)
                if self.active != was_active:
                    state = "ACTIVE" if self.active else "QUIET"
                    print(f"[DEBUG][VOICE] {state} ({dbfs:.1f} dBFS, corr={corr:.2f})", flush=True)
        finally:
            if wav_file:
                wav_file.close()

    def stop(self):
        self._stop.set()
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread:
            self._thread.join(timeout=2)


def mux_to_mkv(video_path, audio_path, mkv_out, actual_fps=30.0):
    scale = 30.0 / max(actual_fps, 1.0)
    if audio_path and audio_path.exists():
        cmd = [
            "ffmpeg", "-y", "-nostats", "-loglevel", "error",
            "-itsscale", f"{scale:.6f}", "-i", str(video_path),
            "-i", str(audio_path),
            "-c:v", "copy", "-c:a", "flac", str(mkv_out),
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-nostats", "-loglevel", "error",
            "-itsscale", f"{scale:.6f}", "-i", str(video_path),
            "-c:v", "copy", str(mkv_out),
        ]
    subprocess.run(cmd, check=True)
    video_path.unlink(missing_ok=True)
    if audio_path:
        audio_path.unlink(missing_ok=True)
    print(f"[DEBUG][SAVE] Saved MKV ({actual_fps:.2f} FPS) to {mkv_out}", flush=True)


def run_loop(
    cv2, camera, cascade, tongue_net, nail_net,
    tongue_thresh, nail_thresh, mic_dev, out_dir, preview,
):
    can_check_window = preview and getattr(cv2, "currentUIFramework", lambda: "")() != "WAYLAND"
    swaymsg = shutil.which("swaymsg") if preview and os.environ.get("SWAYSOCK") else None
    float_attempts = 10 if swaymsg else 0

    perf = ResourceLogger(interval=15.0)
    stage = "WAIT_FACE"
    face_stable_since = None
    no_face_frames = 0
    nail_stable_since = None
    tongue_stable_since = None
    baseline_since = None
    baseline_samples = []
    voice_thresh = VOICE_RMS_DBFS_THRESHOLD
    phonation_started = False
    phonation_start_t = None
    phonation_stage_started = None
    phonation_no_face_frames = 0
    quiet_window = deque()
    last_face_count = -1
    last_nail_count = -1
    last_tongue_out = None

    next_face = next_tongue = next_nail = 0.0
    faces = []
    t_score = None
    nail_dets = []
    pending_tongue = pending_nail = None
    discard_tongue = False
    fps = 0.0
    last_t = monotonic()

    def new_session_paths():
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return (
            out_dir / f".tmp_{stamp}.avi",
            out_dir / f".tmp_{stamp}.wav",
            out_dir / f"prototype1_{stamp}.mkv",
        )

    def finish_session_async():
        nonlocal writer, voice, rec_started_at, frames_written, temp_vid, temp_wav, final_mkv
        if voice:
            voice.stop()
            voice = None
        if writer:
            writer.release()
            writer = None
            elapsed = max(monotonic() - rec_started_at, 0.1) if rec_started_at else 1.0
            actual_fps = frames_written / elapsed
            t = threading.Thread(
                target=mux_to_mkv,
                args=(temp_vid, temp_wav if mic_dev else None, final_mkv, actual_fps),
                daemon=True,
            )
            t.start()
            bg_mux_threads.append(t)
        rec_started_at = None
        frames_written = 0

    out_dir.mkdir(parents=True, exist_ok=True)
    temp_vid, temp_wav, final_mkv = new_session_paths()

    writer = None
    voice = None
    rec_started_at = None
    frames_written = 0
    bg_mux_threads = []

    print("[DEBUG][STAGE] WAIT_FACE: Waiting for a stable face...", flush=True)

    with ThreadPoolExecutor(max_workers=2) as worker:
        try:
            while True:
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise RuntimeError("Could not read a frame from the webcam.")

                now = monotonic()
                dt = now - last_t
                last_t = now
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)

                perf.maybe_log(stage)

                # Face detection runs continuously for the whole video
                if now >= next_face:
                    next_face = now + FACE_INTERVAL
                    faces = detect_faces(cv2, cascade, frame)
                    if len(faces) != last_face_count:
                        last_face_count = len(faces)
                        if last_face_count > 0:
                            print(f"[DEBUG][FACE] Face detected ({last_face_count})", flush=True)
                        else:
                            print("[DEBUG][FACE] Face not detected", flush=True)

                # Write center 70% ROI frame if recording has started
                if writer is not None:
                    h, w = frame.shape[:2]
                    rx1, ry1, rx2, ry2 = center_roi_bounds(w, h)
                    writer.write(frame[ry1:ry2, rx1:rx2])
                    frames_written += 1

                # Stage 1: WAIT_FACE (stabilize 1.5s, then start recording + NAILS)
                if stage == "WAIT_FACE":
                    if len(faces) == 1:
                        if face_stable_since is None:
                            face_stable_since = now
                        elif now - face_stable_since >= 1.5:
                            h, w = frame.shape[:2]
                            rx1, ry1, rx2, ry2 = center_roi_bounds(w, h)
                            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
                            writer = cv2.VideoWriter(str(temp_vid), fourcc, 30.0, (rx2 - rx1, ry2 - ry1))
                            rec_started_at = now
                            frames_written = 0
                            if mic_dev:
                                voice = VoiceMonitor(mic_dev, temp_wav)
                                voice.start()
                            stage = "NAILS_8"
                            print("[DEBUG][STAGE] NAILS_8: Recording started. Show 8 fingernails for 2s.", flush=True)
                    else:
                        face_stable_since = None

                # Stage 2a: NAILS_8 (require >= 6 nails held for 2.0s)
                elif stage == "NAILS_8":
                    h, w = frame.shape[:2]
                    rx1, ry1, rx2, ry2 = center_roi_bounds(w, h)
                    side = round(0.85 * min(rx2 - rx1, ry2 - ry1))
                    left, top = rx1 + ((rx2 - rx1) - side) // 2, (h - side) // 2
                    if pending_nail is not None and pending_nail.done():
                        nail_dets = pending_nail.result()
                        pending_nail = None
                        if len(nail_dets) != last_nail_count:
                            last_nail_count = len(nail_dets)
                            print(f"[DEBUG][NAILS_8] Nails detected: {last_nail_count}/8", flush=True)
                    if pending_nail is None and now >= next_nail:
                        next_nail = now + NAIL_INTERVAL
                        crop = frame[top:top + side, left:left + side].copy()
                        pending_nail = worker.submit(detect_nails, cv2, nail_net, crop, nail_thresh)

                    if len(nail_dets) >= 4:
                        if nail_stable_since is None:
                            nail_stable_since = now
                        elif now - nail_stable_since >= 2.0:
                            nail_dets = []
                            nail_stable_since = None
                            last_nail_count = -1
                            stage = "TONGUE"
                            print("[DEBUG][STAGE] TONGUE: Nails passed! Show your tongue for 2s.", flush=True)
                    else:
                        nail_stable_since = None

                # Stage 3: TONGUE (require >= 0.90 held for 2.0s, then stop tongue detection)
                elif stage == "TONGUE":
                    if len(faces) != 1:
                        t_score = None
                        discard_tongue = True
                    if pending_tongue is not None and pending_tongue.done():
                        res = pending_tongue.result()
                        pending_tongue = None
                        if not discard_tongue:
                            t_score = res
                            is_out = t_score >= tongue_thresh
                            if is_out != last_tongue_out:
                                last_tongue_out = is_out
                                print(
                                    f"[DEBUG][TONGUE] Tongue {'OUT' if is_out else 'IN'} (score={t_score:.2f})",
                                    flush=True,
                                )
                    if len(faces) == 1 and pending_tongue is None and now >= next_tongue:
                        next_tongue = now + TONGUE_INTERVAL
                        discard_tongue = False
                        pending_tongue = worker.submit(tongue_score, tongue_net, prepare_input(cv2, frame, faces[0]))

                    if t_score is not None and t_score >= tongue_thresh:
                        if tongue_stable_since is None:
                            tongue_stable_since = now
                        elif now - tongue_stable_since >= 2.0:
                            t_score = None
                            baseline_since = now
                            baseline_samples = []
                            stage = "NOISE_BASELINE"
                            print("[DEBUG][STAGE] NOISE_BASELINE: Measuring room noise for 3s (stay quiet)...", flush=True)
                    else:
                        tongue_stable_since = None

                # Stage 4: NOISE_BASELINE (3s room noise measurement -> adaptive threshold)
                elif stage == "NOISE_BASELINE":
                    if voice is None:
                        print("[DEBUG][STAGE] No mic available, finishing.", flush=True)
                        break
                    baseline_samples.append(voice.dbfs)
                    if now - baseline_since >= 3.0:
                        noise_floor = float(np.median(baseline_samples))
                        voice_thresh = max(VOICE_RMS_DBFS_THRESHOLD, noise_floor + 8.0)
                        phonation_started = False
                        phonation_start_t = None
                        phonation_stage_started = now
                        phonation_no_face_frames = 0
                        quiet_window.clear()
                        stage = "PHONATION"
                        print(
                            f"[DEBUG][VOICE] Room baseline={noise_floor:.1f} dBFS -> adaptive threshold={voice_thresh:.1f} dBFS",
                            flush=True,
                        )
                        print("[DEBUG][STAGE] PHONATION: Speak now, then stay silent 7s to finish.", flush=True)

                # Stage 5: PHONATION (Priority 1: >=80% quiet over 7s or 45s cap; Priority 2: 35 no-face frames after 35s)
                elif stage == "PHONATION":
                    if voice is None:
                        print("[DEBUG][STAGE] No mic available, finishing session.", flush=True)
                        finish_session_async()
                        no_face_frames = 0
                        stage = "STEP_OUT"
                        print("[DEBUG][STAGE] STEP_OUT: Please step out of the frame for the next session.", flush=True)
                    elif phonation_stage_started and now - phonation_stage_started >= 45.0:
                        print("[DEBUG][STAGE] 45s phonation timeout reached. Saving in background...", flush=True)
                        finish_session_async()
                        no_face_frames = 0
                        stage = "STEP_OUT"
                        print("[DEBUG][STAGE] STEP_OUT: Please step out of the frame for the next session.", flush=True)
                    else:
                        if len(faces) == 0:
                            phonation_no_face_frames += 1
                        else:
                            phonation_no_face_frames = 0
                        if (
                            phonation_stage_started
                            and now - phonation_stage_started >= 35.0
                            and phonation_no_face_frames >= 35
                        ):
                            print("[DEBUG][STAGE] Subject left frame after 35s. Saving in background...", flush=True)
                            finish_session_async()
                            no_face_frames = 0
                            stage = "STEP_OUT"
                            print("[DEBUG][STAGE] STEP_OUT: Please step out of the frame for the next session.", flush=True)
                            continue
                        if voice.dbfs >= voice_thresh and voice.voicing_corr >= 0.45:
                            if not phonation_started:
                                phonation_started = True
                                phonation_start_t = now
                                print(
                                    f"[DEBUG][VOICE] Phonation detected ({voice.dbfs:.1f} dBFS, corr={voice.voicing_corr:.2f}).",
                                    flush=True,
                                )
                        if phonation_started:
                            quiet_window.append((now, voice.dbfs < voice_thresh))
                            while quiet_window and now - quiet_window[0][0] > 7.0:
                                quiet_window.popleft()
                            if now - phonation_start_t >= 7.0 and quiet_window:
                                quiet_ratio = sum(1 for _, q in quiet_window if q) / len(quiet_window)
                                if quiet_ratio >= 0.80:
                                    print(
                                        f"[DEBUG][STAGE] 7s window {quiet_ratio * 100:.0f}% quiet. Saving in background...",
                                        flush=True,
                                    )
                                    finish_session_async()
                                    no_face_frames = 0
                                    stage = "STEP_OUT"
                                    print("[DEBUG][STAGE] STEP_OUT: Please step out of the frame for the next session.", flush=True)

                # Stage 6: STEP_OUT (wait for 15 consecutive no-face frames, then reset for next subject)
                elif stage == "STEP_OUT":
                    if len(faces) == 0:
                        no_face_frames += 1
                        if no_face_frames >= 15:
                            temp_vid, temp_wav, final_mkv = new_session_paths()
                            face_stable_since = None
                            no_face_frames = 0
                            nail_stable_since = None
                            tongue_stable_since = None
                            baseline_since = None
                            baseline_samples = []
                            phonation_started = False
                            phonation_start_t = None
                            phonation_stage_started = None
                            quiet_window.clear()
                            stage = "WAIT_FACE"
                            print("[DEBUG][STAGE] WAIT_FACE: Ready for next subject...", flush=True)
                    else:
                        no_face_frames = 0

                if not preview:
                    continue

                green = (110, 232, 120)
                white = (235, 235, 235)
                h, w = frame.shape[:2]
                rx1, ry1, rx2, ry2 = center_roi_bounds(w, h)
                cv2.rectangle(frame, (rx1, ry1), (rx2, ry2 - 1), (100, 100, 100), 1)
                for fx, fy, fw, fh in faces:
                    cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), green, 2)

                if stage == "NAILS_8":
                    side = round(0.85 * min(rx2 - rx1, ry2 - ry1))
                    left, top = rx1 + ((rx2 - rx1) - side) // 2, (h - side) // 2
                    gcol = green if len(nail_dets) >= 4 else (200, 200, 200)
                    cv2.rectangle(frame, (left, top), (left + side, top + side), gcol, 2)
                    for (nx, ny, nw, nh), _ in nail_dets:
                        cv2.rectangle(frame, (left + nx, top + ny), (left + nx + nw, top + ny + nh), green, 2)

                cv2.rectangle(frame, (8, 8), (460, 92), (23, 23, 23), -1)
                cv2.putText(
                    frame, f"Stage: {stage}  |  {fps:.1f} FPS  |  RAM: {perf.ram_mb():.0f} MB",
                    (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.52, green, 1, cv2.LINE_AA,
                )
                prompts = {
                    "WAIT_FACE": "Look at the camera to start recording...",
                    "NAILS_8": f"Show 8 fingernails for 2s ({len(nail_dets)}/4+)",
                    "TONGUE": f"Show tongue >= {tongue_thresh:.2f} for 2s (now: {t_score:.2f})" if t_score else "Show your tongue for 2s",
                    "NOISE_BASELINE": f"Measuring room noise 3s ({voice.dbfs:.1f} dBFS)" if voice else "No mic",
                    "PHONATION": f"Speak (>{voice_thresh:.1f} dBFS), then 7s silence ({voice.dbfs:.1f} dBFS)" if voice else "No mic",
                    "STEP_OUT": "Session saved! Please step out of the frame...",
                }
                cv2.putText(
                    frame, prompts[stage], (16, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.48, white, 1, cv2.LINE_AA,
                )
                cv2.putText(
                    frame, "Q / Esc to quit", (16, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 170, 170), 1, cv2.LINE_AA,
                )

                cv2.imshow(WINDOW, frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                    break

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
                            break
                    except cv2.error as exc:
                        if exc.code != cv2.Error.StsNullPtr:
                            raise
                        break
        finally:
            if voice:
                voice.stop()
            if writer:
                writer.release()
                elapsed = max(monotonic() - rec_started_at, 0.1) if rec_started_at else 1.0
                actual_fps = frames_written / elapsed
                mux_to_mkv(temp_vid, temp_wav if mic_dev else None, final_mkv, actual_fps)
            for t in bg_mux_threads:
                t.join(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", default="/dev/video0", help="Linux webcam device path")
    parser.add_argument("--width", type=int, default=1280, help="Capture width (default: 1280)")
    parser.add_argument("--height", type=int, default=720, help="Capture height (default: 720)")
    parser.add_argument("--mic", help="Preferred ALSA microphone device")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "recordings", help="Output MKV directory")
    parser.add_argument("--cascade", type=Path, help="Override frontal-face cascade XML")
    parser.add_argument("--tongue-threshold", type=float, default=0.90)
    parser.add_argument("--nail-threshold", type=float, default=0.35)
    parser.add_argument("--headless", action="store_true", help="Run without a preview window")
    parser.add_argument("--only-phonation-test", action="store_true", help="Audio-only headless phonation test")
    args = parser.parse_args()

    if args.only_phonation_test:
        mic_dev = discover_microphone(args.mic)
        if not mic_dev:
            parser.exit(1, "No working microphone found for --only-phonation-test.\n")
        voice = VoiceMonitor(mic_dev, None)
        voice.start()
        try:
            print("[DEBUG][TEST] Measuring 3s room noise baseline (stay quiet)...", flush=True)
            t0 = monotonic()
            samples = []
            while monotonic() - t0 < 3.0:
                samples.append(voice.dbfs)
                threading.Event().wait(0.1)
            noise_floor = float(np.median(samples))
            thresh = max(VOICE_RMS_DBFS_THRESHOLD, noise_floor + 8.0)
            print(f"[DEBUG][TEST] Baseline={noise_floor:.1f} dBFS -> threshold={thresh:.1f} dBFS. Speak now (Ctrl+C to stop)...", flush=True)
            last_voiced = None
            while True:
                is_voiced = (voice.dbfs >= thresh) and (voice.voicing_corr >= 0.45)
                if is_voiced != last_voiced:
                    last_voiced = is_voiced
                    tag = "VOICED" if is_voiced else "QUIET/NOISE"
                    print(f"[DEBUG][PHONATION] {tag} | {voice.dbfs:.1f} dBFS | corr={voice.voicing_corr:.2f}", flush=True)
                threading.Event().wait(0.1)
        except KeyboardInterrupt:
            print("\nStopped.", flush=True)
        finally:
            voice.stop()
        return

    preview = not args.headless
    if preview:
        display = os.environ.get("DISPLAY")
        wayland = os.environ.get("WAYLAND_DISPLAY")
        if not (display or wayland):
            parser.error("Preview requires a desktop display. Use --headless to run without it.")
        platform = os.environ.get("QT_QPA_PLATFORM")
        if display and wayland and platform in (None, "", "wayland", "wayland-egl"):
            os.environ["QT_QPA_PLATFORM"] = f"{platform or 'wayland'};xcb"

    import cv2

    cv2.setNumThreads(1)
    print("[DEBUG][INIT] Loading Haar cascade and ONNX models...", flush=True)
    cascade_file = args.cascade or default_cascade(cv2)
    cascade = cv2.CascadeClassifier(str(cascade_file))
    if cascade.empty():
        parser.exit(1, f"Could not load face cascade {cascade_file}\n")

    local_tongue = ROOT / "models" / "student.onnx"
    local_nail = ROOT / "models" / "nail_detector.onnx"
    tongue_net = cv2.dnn.readNetFromONNX(str(local_tongue if local_tongue.is_file() else tongue_model_path()))
    nail_net = cv2.dnn.readNetFromONNX(str(local_nail if local_nail.is_file() else nail_model_path()))
    mic_dev = discover_microphone(args.mic)

    camera = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Could not open webcam {args.camera}.")
        camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
        camera.set(cv2.CAP_PROP_FPS, 30)
        camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if preview:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            cv2.resizeWindow(WINDOW, 800, 600)
        try:
            run_loop(
                cv2, camera, cascade, tongue_net, nail_net,
                args.tongue_threshold, args.nail_threshold, mic_dev, args.out_dir, preview,
            )
        finally:
            if preview:
                cv2.destroyAllWindows()
    finally:
        camera.release()


if __name__ == "__main__":
    main()
