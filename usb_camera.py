"""Read a Linux USB webcam continuously and write clips on a fixed time grid."""
from threading import Event, Lock, Thread
from time import monotonic


class USBCamera:
    fps = 25

    def __init__(self, cv2, device):
        self.cv2 = cv2
        self.capture = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.stop = Event()
        self.ready = Event()
        self.lock = Lock()
        self.errors = []
        self.latest = None
        self.writer = None
        self.thread = None
        try:
            if not self.capture.isOpened():
                raise RuntimeError(f"Cannot open USB camera {device}. Check /dev/video* and device permissions.")
            self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.capture.set(cv2.CAP_PROP_FPS, self.fps)
            self.thread = Thread(target=self._read, daemon=True)
            self.thread.start()
            if not self.ready.wait(timeout=12) or self.latest is None:
                raise RuntimeError(f"USB camera {device} did not deliver a frame.")
        except BaseException:
            self.close()
            raise

    def _read(self):
        try:
            while not self.stop.is_set():
                ok, frame = self.capture.read()
                if not ok:
                    raise RuntimeError("USB camera stopped delivering frames.")
                now = monotonic()
                with self.lock:
                    if self.writer is not None:
                        # Keep the recording duration tied to wall time even if the webcam drops frames.
                        due = min(int((now - self.started) * self.fps), self.frame_limit)
                        self._write_until(due)
                    self.latest = frame
                self.ready.set()
        except Exception as error:
            self.errors.append(error)
            self.ready.set()
        finally:
            self.capture.release()

    def _write_until(self, count):
        while self.frame_count < count:
            self.writer.write(self.latest)
            self.frame_count += 1

    def start_recording(self, path, seconds):
        with self.lock:
            if self.errors:
                raise RuntimeError(f"USB camera failure: {self.errors[0]}")
            height, width = self.latest.shape[:2]
            writer = self.cv2.VideoWriter(
                str(path), self.cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (width, height))
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"Could not open video writer for {path}")
            self.writer = writer
            self.frame_count = 0
            self.frame_limit = seconds * self.fps
            self.started = monotonic()
            return self.started

    def finish_recording(self, complete):
        with self.lock:
            if self.writer is not None:
                try:
                    if complete and not self.errors:
                        self._write_until(self.frame_limit)
                finally:
                    self.writer.release()
                    self.writer = None

    def read_frame(self, size):
        if self.errors:
            raise RuntimeError(f"USB camera failure: {self.errors[0]}")
        with self.lock:
            frame = self.latest
        return self.cv2.cvtColor(self.cv2.resize(frame, size), self.cv2.COLOR_BGR2RGB)

    def close(self):
        self.stop.set()
        if self.thread is None:
            self.capture.release()
        else:
            self.thread.join(timeout=12)
        self.finish_recording(complete=False)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
