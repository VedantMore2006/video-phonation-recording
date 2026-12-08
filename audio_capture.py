"""Uncompressed session audio and lossless audio/video muxing."""
from pathlib import Path
import signal
import subprocess
from time import monotonic


RATE = 48_000


class AudioCapture:
    def __init__(self, path, device, seconds, backend="alsa"):
        self.path = Path(path)
        if backend == "alsa":
            command = ["arecord", "-q", "-D", device, "-t", "wav", "-f", "S24_3LE",
                       "-r", str(RATE), "-c", "1", "-d", str(seconds), str(self.path)]
        else:
            command = ["ffmpeg", "-nostats", "-loglevel", "error", "-f", "pulse",
                       "-sample_rate", str(RATE), "-channels", "1", "-c:a", "pcm_s24le",
                       "-i", device, "-t", str(seconds), "-c:a", "pcm_s24le", str(self.path)]
        self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, start_new_session=True)
        self.started = monotonic()

    def poll(self):
        return self.process.poll()

    def finish(self, interrupted=False):
        if interrupted and self.poll() is None:
            self.process.send_signal(signal.SIGINT)
        try:
            result = self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
            raise RuntimeError("Microphone capture did not stop")
        if result and not interrupted:
            raise RuntimeError("Microphone capture failed. Check the capture device and its 24-bit support.")


def mux_audio(video, audio, output, offset=0.0):
    subprocess.run([
        "ffmpeg", "-nostats", "-loglevel", "error", "-i", str(video),
        "-itsoffset", str(offset), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0",
        "-c", "copy", str(output),
    ], check=True)
