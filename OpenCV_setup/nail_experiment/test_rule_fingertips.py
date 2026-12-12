"""Evaluate a lightweight rule-based YCrCb skin-contour fingertip proposal on test clips."""

import argparse
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
DEFAULT_TEST_DIR = Path(__file__).resolve().parent / "data" / "test_clips"


def find_fingertip_boxes(bgr, min_area_ratio=0.08, box_size=36):
    """Return candidate fingertip (x, y, w, h) boxes from YCrCb skin contour + hull."""
    h, w = bgr.shape[:2]
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0, 133, 77]), np.array([255, 173, 127]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    hand = max(contours, key=cv2.contourArea)
    if cv2.contourArea(hand) < min_area_ratio * (h * w):
        return []

    hull_idx = cv2.convexHull(hand, returnPoints=False)
    if hull_idx is None or len(hull_idx) < 4:
        return []

    defects = cv2.convexityDefects(hand, hull_idx)
    if defects is None:
        return []

    candidates = []
    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        if d < 1200:  # depth threshold (in 1/256 px)
            continue
        start = hand[s][0]
        end = hand[e][0]
        far = hand[f][0]

        a = np.linalg.norm(end - start)
        b = np.linalg.norm(far - start)
        c = np.linalg.norm(far - end)
        if b * c == 0:
            continue
        angle = np.degrees(np.arccos(np.clip((b * b + c * c - a * a) / (2 * b * c), -1.0, 1.0)))
        if angle < 85:
            candidates.append(tuple(start))
            candidates.append(tuple(end))

    # Deduplicate nearby fingertip points
    tips = []
    for pt in candidates:
        if all(np.hypot(pt[0] - t[0], pt[1] - t[1]) > 22 for t in tips):
            tips.append(pt)

    half = box_size // 2
    boxes = []
    for cx, cy in tips[:5]:
        x1 = max(0, cx - half)
        y1 = max(0, cy - half)
        x2 = min(w, cx + half)
        y2 = min(h, cy + half)
        boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-clips-dir", type=Path, default=DEFAULT_TEST_DIR)
    args = parser.parse_args()

    for clip_dir in sorted(args.test_clips_dir.iterdir()):
        if not clip_dir.is_dir():
            continue
        images = sorted(p for p in clip_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not images:
            continue
        passed = 0
        for img_path in images:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            boxes = find_fingertip_boxes(bgr)
            if len(boxes) >= 2:
                passed += 1
        tag = "POS" if clip_dir.name.endswith("_positive") else "NEG"
        print(f"[{tag}] {clip_dir.name} ({len(images)} frames): >=2 fingertips={passed / len(images) * 100:.1f}%")


if __name__ == "__main__":
    main()
