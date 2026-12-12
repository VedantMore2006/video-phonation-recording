# OpenCV nail experiment

Run the laptop preview from the repository root:

```bash
python OpenCV_setup/nail_experiment/detect_nails.py
```

Hold the back of one hand close to the webcam, with the nails inside the guide box. The preview marks candidate fingernails and turns the guide green when it finds at least two. Press Q or Esc to close it. Use `--image PATH` to inspect a local still image in the terminal or `--threshold` to vary the default confidence cutoff of 0.35.

The first run caches the pinned HemoLens ONNX fingernail detector. OpenCV runs it locally on up to four close crops per second. The nail boxes are evidence of visible fingernails. The experiment assumes one hand in the guide and has no separate classifier for which side of the hand is facing the camera. [HemoLens and its MIT license](https://github.com/yelabb/hemolens)

Try both hands, then repeat with the palm facing the camera, a side view, partially obscured nails, and an empty frame. Check the two-nail requirement before tuning the cutoff. The public-photo checks showed missed nails on some back-of-hand views. Webcam accuracy and Pi Zero performance need testing.
