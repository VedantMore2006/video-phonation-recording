# Video phonation recording

Headless capture for a Raspberry Pi 4 with a USB webcam, microphone, and speaker. A stable face starts a 60-second session. Spoken prompts request fingernails, then tongue, then phonation. Each pending visibility prompt repeats every five seconds. Unfinished checks may continue past second 30. Inference stops once both pass, or when the session ends. After saving, the camera waits for the frame to clear before arming again.

Each session folder contains an audio/video Matroska recording, an uncompressed 48 kHz, 24-bit mono `audio.wav`, and a JSON file with prompt and detection times. An incomplete session means the phonation instruction did not finish playing before the deadline. Prompt sound can be picked up by the microphone. The default instruction asks for two steady “ah” sounds of 3–4 seconds each with a 1–2 second pause and can be replaced with `--phonation`.

## Setup on Raspberry Pi 4

Use Raspberry Pi OS Lite Bookworm **64-bit** with its system Python 3.11. Check both the OS package architecture and Python before installing:

```bash
dpkg --print-architecture
/usr/bin/python3 --version
```

Expect `arm64` and `Python 3.11.x`. The ARM64 wheels do not install on an `armhf` (32-bit) userland, even if the kernel reports `aarch64`. Use the Pi requirements file for this hardware so pip selects the documented wheel targets and matching NumPy/OpenCV versions. The Pi file pins the older MediaPipe 0.10.18 ARM64 wheel, a compatible NumPy/OpenCV pair, and the smaller LiteRT 1.2.0 wheel. The pins target Bookworm's CPython 3.11 specifically.

The headless recorder opens a USB webcam through Linux V4L2. Use the Pi's system Python to create its virtual environment. Conda remains the desktop setup.

```bash
sudo apt update
sudo xargs -a requirements-pi-apt.txt apt install -y
/usr/bin/python3 -m venv .venv-pi
.venv-pi/bin/python -m pip install -r requirements-pi.txt
.venv-pi/bin/python -m pip check
.venv-pi/bin/python setup_models.py
.venv-pi/bin/python recorder.py --check
v4l2-ctl --list-devices
.venv-pi/bin/python recorder.py --camera /dev/video0 --microphone default --speaker default
```

Use the webcam's capture node from the device list if it differs from `/dev/video0`. The microphone defaults to ALSA and the speaker uses ALSA. Select a PulseAudio or PipeWire-Pulse input explicitly with `--audio-backend pulse`.

Use `arecord -l` and `aplay -L` to list capture hardware and playback devices. With PulseAudio, list sources with `pactl list short sources`. Verify the selected source and speaker on the Pi. The Pi records the estimated audio start offset, which can be calibrated with `--audio-offset` after checking sync with a visible and audible clap.

## Visibility models

BlazeFace still triggers the recording. The default nail check uses the 21 MediaPipe hand landmarks to look for a camera-facing back of one hand with at least two extended, in-frame fingertips. This checks the pose that exposes nails. It cannot verify individual nail pixels. The tongue check reads the tongue-out output from MediaPipe Face Mesh V2 through LiteRT. Each check requires two positive samples. The checks run at about four samples per second and only during their respective stages.

On Arch Linux, install the system tools with Pacman:

```bash
sudo pacman -S --needed ffmpeg espeak-ng alsa-utils v4l-utils libglvnd portaudio
```

On the desktop, create the isolated environment with Conda, install the Python requirements, and fetch the official models:

```bash
conda create -n video-phonation-recording python=3.11 pip
conda activate video-phonation-recording
python -m pip install -r requirements.txt
python setup_models.py
```

Optional `--nails-model` and `--tongue-model` arguments accept the original ONNX classifier format: a float32 NCHW RGB tensor of shape `1 × 3 × 160 × 160` scaled to [0, 1], with one positive-class probability as output.

## Desktop preview

Run this from the project directory in a graphical desktop session with webcam access.

```bash
python desktop_preview.py --manual
```

Hold your face still until the preview says **Face detected**. Show your fingernails and press Space, then show your tongue and press Space again. The phonation instruction appears after both confirmations. Covering the lens before a stable face is detected should leave the recorder waiting. Covering it during a session should keep recording. Press Q or Esc to quit.

The preview overlays are visible on screen. Saved video contains the original camera imagery. Use `--camera 1` for another webcam, `--video-only` to test without a microphone, or `--audio-backend alsa --microphone DEVICE` to use an ALSA input on Linux. Run without `--manual` for automatic detection. Manual confirmations are labeled in the session log.

Desktop preview plays each instruction through the speaker, including during `--video-only` runs. Test the speaker independently with `python desktop_preview.py --speaker-test`. Choose a different ALSA playback device with `--speaker DEVICE` if needed. For automatic confirmation, run `python desktop_preview.py` after installing LiteRT and fetching both task bundles.

## Voice capture and quality checks

Select a microphone/interface that delivers native 48 kHz and 24-bit audio with usable response from 50 Hz to 8 kHz. For direct ALSA capture, select the `hw:CARD,DEV` input that supports packed 24-bit mono. Set a fixed input gain and disable AGC, noise suppression, compression, and other device or OS enhancements. The recorder adds no audio processing. Keep the original WAV at 48 kHz and downsample only in feature extraction to match the training recordings. Adjust gain with the actual speaker and microphone placement, aiming for phonation peaks from −6 to −3 dBFS.

Run quality checks after capture:

```bash
python audio_quality.py recordings/desktop/SESSION
python audio_quality.py recordings/SESSION --quiet 15 17 --ambient-dba 40
```

The report records clipping, peak and RMS levels, quiet noise floor, estimated SNR, energy onset, steady voiced duration, cue latency, and gaps. The voicing check uses window-corrected autocorrelation over 60–400 Hz with a 25 ms Hamming window, 10 ms hop, and correlation threshold above 0.45. It is a lightweight voicing check, so use the training feature extractor for F0 features. Supply a known quiet interval in WAV seconds when possible. Otherwise the tool estimates the noise floor from the tail. The ambient dBA value requires an independent calibrated reading. The recorder keeps the raw take and the offline report labels it for acceptance, review, or rejection.
