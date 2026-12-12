# OpenCV tongue experiment

The laptop experiment passed the live user check for tongue out and tongue in at the 0.8 cutoff.

From the repository root, run the separate webcam preview:

```bash
python OpenCV_setup/tongue_experiment/detect_face_and_tongue.py
```

The first run downloads face-lens v1 into your local cache. The preview shows the tongue-out score when one face is in view. It evaluates up to four crops per second on a worker thread and shows the raw model score beside its current decision. The default cutoff is 0.8. Use `--threshold` to try another value or `--headless` to print scores in the terminal. Press Q or Esc to close the preview.

The crop uses the OpenCV Haar face box as an approximation of the landmark-aligned crop used in training. Test a held-out recording containing tongue out, mouth open while saying “ah,” and regular talking or smiling before choosing a cutoff. [face-lens by snakajima, CC BY 4.0](https://huggingface.co/snakajima/face-lens)
