"""Train and evaluate an OpenCV HOG + Linear SVM classifier on guide-box crops."""

import argparse
from pathlib import Path

import cv2
import numpy as np


WIN_SIZE = (128, 128)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_MODEL_OUT = Path(__file__).resolve().parent / "models" / "hog_svm_nails.yml"


def create_hog():
    return cv2.HOGDescriptor(
        _winSize=WIN_SIZE,
        _blockSize=(16, 16),
        _blockStride=(8, 8),
        _cellSize=(8, 8),
        _nbins=9,
    )


def extract_hog(hog, img_path):
    gray = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    resized = cv2.resize(gray, WIN_SIZE, interpolation=cv2.INTER_AREA)
    return hog.compute(resized).reshape(-1)


def load_folder(hog, folder, label):
    features, labels = [], []
    if not folder.exists():
        return features, labels
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        feat = extract_hog(hog, p)
        if feat is not None:
            features.append(feat)
            labels.append(label)
    return features, labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pos-dir", type=Path, default=DEFAULT_DATA_DIR / "labeled_train" / "positive")
    parser.add_argument("--neg-dir", type=Path, default=DEFAULT_DATA_DIR / "train" / "negative")
    parser.add_argument("--test-clips-dir", type=Path, default=DEFAULT_DATA_DIR / "test_clips")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT)
    parser.add_argument("--c", type=float, default=0.1, help="Linear SVM C parameter")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation fraction")
    parser.add_argument("--balance", action="store_true", help="Evenly subsample majority class to match minority")
    args = parser.parse_args()

    hog = create_hog()
    pos_x, pos_y = load_folder(hog, args.pos_dir, 1)
    neg_x, neg_y = load_folder(hog, args.neg_dir, -1)
    if args.balance and pos_x and neg_x:
        target = min(len(pos_x), len(neg_x))
        if len(pos_x) > target:
            step = len(pos_x) / target
            pos_x = [pos_x[int(i * step)] for i in range(target)]
            pos_y = pos_y[:target]
        if len(neg_x) > target:
            step = len(neg_x) / target
            neg_x = [neg_x[int(i * step)] for i in range(target)]
            neg_y = neg_y[:target]
    print(f"Loaded train set: positive={len(pos_x)}, negative={len(neg_x)}")

    if not pos_x or not neg_x:
        raise RuntimeError("Need both positive and negative training images.")

    X = np.array(pos_x + neg_x, dtype=np.float32)
    y = np.array(pos_y + neg_y, dtype=np.int32)

    rng = np.random.default_rng(42)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    val_n = int(len(X) * args.val_split)
    X_val, y_val = X[:val_n], y[:val_n]
    X_train, y_train = X[val_n:], y[val_n:]

    svm = cv2.ml.SVM_create()
    svm.setType(cv2.ml.SVM_C_SVC)
    svm.setKernel(cv2.ml.SVM_LINEAR)
    svm.setC(args.c)
    svm.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER + cv2.TERM_CRITERIA_EPS, 1000, 1e-4))

    print(f"Training Linear SVM (C={args.c}) on {len(X_train)} samples...")
    svm.train(X_train, cv2.ml.ROW_SAMPLE, y_train)

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    svm.save(str(args.model_out))
    print(f"Saved model to {args.model_out}")

    if len(X_val):
        _, preds = svm.predict(X_val)
        preds = preds.reshape(-1).astype(np.int32)
        acc = (preds == y_val).mean() * 100
        tp = ((preds == 1) & (y_val == 1)).sum()
        fp = ((preds == 1) & (y_val == -1)).sum()
        fn = ((preds == -1) & (y_val == 1)).sum()
        tn = ((preds == -1) & (y_val == -1)).sum()
        print(f"Validation ({len(X_val)}): acc={acc:.2f}% | TP={tp} FP={fp} TN={tn} FN={fn}")

    if args.test_clips_dir.exists():
        print("\nHeld-out test clips:")
        for clip_dir in sorted(args.test_clips_dir.iterdir()):
            if not clip_dir.is_dir():
                continue
            expected = 1 if clip_dir.name.endswith("_positive") else -1
            cx, _ = load_folder(hog, clip_dir, expected)
            if not cx:
                continue
            _, preds = svm.predict(np.array(cx, dtype=np.float32))
            preds = preds.reshape(-1).astype(np.int32)
            pos_rate = (preds == 1).mean() * 100
            tag = "POS" if expected == 1 else "NEG"
            print(f"  [{tag}] {clip_dir.name} ({len(cx)} frames): passed_green={pos_rate:.1f}%")


if __name__ == "__main__":
    main()
