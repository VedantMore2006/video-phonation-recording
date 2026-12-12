"""Train a tiny 32x32 HOG + Linear SVM on rule-based fingertip patches and evaluate 2-stage pipeline."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from test_rule_fingertips import find_fingertip_boxes


WIN_SIZE = (32, 32)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_MODEL_OUT = Path(__file__).resolve().parent / "models" / "hog_svm_fingertip.yml"


def create_hog():
    return cv2.HOGDescriptor(
        _winSize=WIN_SIZE,
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )


def patch_hog(hog, bgr, box):
    x, y, w, h = box
    crop = bgr[y:y + h, x:x + w]
    if crop.size == 0:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, WIN_SIZE, interpolation=cv2.INTER_AREA)
    return hog.compute(resized).reshape(-1)


def collect_patches(hog, folder, label, max_images=1200):
    feats, labels = [], []
    if not folder.exists():
        return feats, labels
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if len(images) > max_images:
        step = len(images) / max_images
        images = [images[int(i * step)] for i in range(max_images)]
    for p in images:
        bgr = cv2.imread(str(p))
        if bgr is None:
            continue
        for box in find_fingertip_boxes(bgr):
            feat = patch_hog(hog, bgr, box)
            if feat is not None:
                feats.append(feat)
                labels.append(label)
    return feats, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pos-dir", type=Path, default=DEFAULT_DATA_DIR / "labeled_train" / "positive")
    parser.add_argument("--neg-dir", type=Path, default=DEFAULT_DATA_DIR / "train" / "negative")
    parser.add_argument("--test-clips-dir", type=Path, default=DEFAULT_DATA_DIR / "test_clips")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--c", type=float, default=0.1)
    args = parser.parse_args()

    hog = create_hog()
    pos_x, pos_y = collect_patches(hog, args.pos_dir, 1, max_images=1200)
    neg_x, neg_y = collect_patches(hog, args.neg_dir, -1, max_images=2500)
    print(f"Collected fingertip patches: positive={len(pos_x)}, negative={len(neg_x)}")

    target = min(len(pos_x), len(neg_x))
    if target == 0:
        raise RuntimeError("No fingertip patches collected.")
    pos_x, pos_y = pos_x[:target], pos_y[:target]
    neg_x, neg_y = neg_x[:target], neg_y[:target]

    X = np.array(pos_x + neg_x, dtype=np.float32)
    y = np.array(pos_y + neg_y, dtype=np.int32)
    idx = np.random.default_rng(42).permutation(len(X))
    X, y = X[idx], y[idx]

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(args.c)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-4))
    svm.train(X, cv2.ml.ROW_SAMPLE, y)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    svm.save(str(args.model_out))
    print(f"Saved tiny fingertip SVM to {args.model_out}")

    print("\nHeld-out test clips (2-stage: YCrCb contour + 32x32 HOG+SVM >= 2 nails):")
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
            nail_count = 0
            for box in boxes:
                feat = patch_hog(hog, bgr, box)
                if feat is not None:
                    _, pred = svm.predict(feat.reshape(1, -1).astype(np.float32))
                    if int(pred[0, 0]) == 1:
                        nail_count += 1
            if nail_count >= 2:
                passed += 1
        tag = "POS" if clip_dir.name.endswith("_positive") else "NEG"
        print(f"  [{tag}] {clip_dir.name} ({len(images)} frames): passed_green={passed / len(images) * 100:.1f}%")


if __name__ == "__main__":
    main()
