"""Auto-generate YOLO-format nail bounding boxes from MediaPipe fingertip landmarks."""

import argparse
from pathlib import Path
import random
import shutil

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


DEFAULT_MODEL = (
    Path(__file__).resolve().parents[2] / "MediaPipe_setup" / "models" / "hand_landmarker.task"
)
# (DIP, TIP) landmark pairs for thumb, index, middle, ring, pinky
FINGER_TIP_PAIRS = ((3, 4), (7, 8), (11, 12), (15, 16), (19, 20))
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def fingertip_yolo_box(dip, tip, min_size=0.04, pad=1.35):
    """Build a normalized YOLO (cx, cy, w, h) box around the distal fingertip/nail."""
    # Center slightly toward TIP from DIP
    cx = 0.3 * dip.x + 0.7 * tip.x
    cy = 0.3 * dip.y + 0.7 * tip.y
    dist = ((tip.x - dip.x) ** 2 + (tip.y - dip.y) ** 2) ** 0.5
    size = max(min_size, dist * pad)
    w = min(size, 0.25)
    h = min(size, 0.25)
    if not (0.02 <= cx <= 0.98 and 0.02 <= cy <= 0.98):
        return None
    return (
        max(0.0, min(1.0, cx)),
        max(0.0, min(1.0, cy)),
        w,
        h,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pos-dir", type=Path, required=True, help="Positive back-of-hand images")
    parser.add_argument("--neg-dir", type=Path, help="Optional negative images (empty YOLO labels)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output YOLO dataset directory")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--val-split", type=float, default=0.2)
    parser.add_argument("--max-neg", type=int, default=1200, help="Cap negative samples")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    for split in ("train", "val"):
        (args.out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    base_options = python.BaseOptions(model_asset_path=str(args.model))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )

    pos_images = sorted(p for p in args.pos_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    rng = random.Random(42)

    pos_saved = 0
    boxes_total = 0
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for img_path in pos_images:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)
            if not result.hand_landmarks:
                continue

            lms = result.hand_landmarks[0]
            lines = []
            for dip_id, tip_id in FINGER_TIP_PAIRS:
                box = fingertip_yolo_box(lms[dip_id], lms[tip_id])
                if box is not None:
                    cx, cy, w, h = box
                    lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            if len(lines) < 2:
                continue

            split = "val" if rng.random() < args.val_split else "train"
            shutil.copy2(img_path, args.out_dir / "images" / split / img_path.name)
            (args.out_dir / "labels" / split / f"{img_path.stem}.txt").write_text("\n".join(lines) + "\n")
            pos_saved += 1
            boxes_total += len(lines)

    neg_saved = 0
    if args.neg_dir and args.neg_dir.exists():
        neg_images = sorted(p for p in args.neg_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if len(neg_images) > args.max_neg:
            step = len(neg_images) / args.max_neg
            neg_images = [neg_images[int(i * step)] for i in range(args.max_neg)]
        for img_path in neg_images:
            split = "val" if rng.random() < args.val_split else "train"
            shutil.copy2(img_path, args.out_dir / "images" / split / f"neg_{img_path.name}")
            (args.out_dir / "labels" / split / f"neg_{img_path.stem}.txt").write_text("")
            neg_saved += 1

    yaml_text = (
        f"path: {args.out_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: nail\n"
    )
    (args.out_dir / "data.yaml").write_text(yaml_text)
    print(f"Done. pos_images={pos_saved} (boxes={boxes_total}), neg_images={neg_saved}")
    print(f"YOLO config written to {args.out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
