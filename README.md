# Video phonation recording

The prototype detects frontal faces using OpenCV and a Linux webcam. It prints `Face detected` and `Face lost` as the scene changes. This first milestone is face detection only.

## Test on a Linux laptop

From a terminal in your desktop session, run this with a GUI-enabled OpenCV installation:

```bash
python OpenCV_setup/detect_face.py --camera /dev/video0
```

The resizable preview requests 640 × 480 capture at 30 FPS and displays the measured preview FPS and face status. In Sway, it opens as a floating window. Press Q or Esc in the preview, or Ctrl+C in the terminal, to quit. In a Wayland session with XWayland available, the preview gives Qt an X11 fallback via `QT_QPA_PLATFORM`. Use `--headless` to run over SSH. [Qt platform selection](https://doc.qt.io/qt-6/qpa.html)

## Run on Raspberry Pi OS Lite

Plug the webcam into the Pi Zero's **USB data** port with a micro-USB OTG adapter. Power the Pi through its separate **PWR IN** port. A powered USB hub can supply the webcam and any additional USB peripherals. [Raspberry Pi Zero hardware documentation](https://www.raspberrypi.com/documentation/computers/zero.html)

From the repository root, install OpenCV and its cascade data, then find your camera:

```bash
sudo apt update
sudo apt install python3-opencv opencv-data v4l-utils
v4l2-ctl --list-devices
/usr/bin/python3 OpenCV_setup/detect_face.py --camera /dev/video0 --headless
```

Use the webcam's capture node if it differs from `/dev/video0`. Look at the camera in even light, then move out of frame to check both messages. Press Ctrl+C to stop.

The detector requests 320 × 240 capture at 10 FPS and scans grayscale frames up to four times per second on one OpenCV thread. It uses OpenCV's frontal-face Haar cascade from the OS package. [OpenCV cascade guide](https://legacy-docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html) · [Debian cascade files](https://packages.debian.org/bookworm/all/opencv-data/filelist)

## USB webcam options

- **Logitech C270** is the first choice for the face-only prototype. It supports 360p, 480p, and 720p over USB 2.0. [Logitech C270 specifications](https://support.logi.com/hc/en-us/articles/360023462093-Logitech-HD-Webcam-C270-Technical-Specifications)
- **Logitech C920s** is the upgrade if you also want autofocus and 1080p capture for later close-up work. Use the same low-resolution settings for face detection on the Zero. [Logitech C920s datasheet](https://media.distrelec.com/Web/Downloads/_t/ds/Logitec_C920s_eng_tds.pdf)

## Previous recorder

The full recorder, desktop preview, models, and original setup instructions are in [MediaPipe_setup](MediaPipe_setup/README.md). Local recordings are in the top-level `recordings/` directory.
