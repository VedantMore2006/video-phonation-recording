"""Auto-label guide-box crops into positive/negative using MediaPipe Hand Landmarker."""

import argparse
from pathlib import Path
import shutil

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


DEFAULT_MODEL = (
    Path(__file__).resolve().parents[2] / "MediaPipe_setup" / "models" / "hand_landmarker.task"
)
FINGERTIP_IDS = (4, 8, 12, 16, 20)
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def is_back_of_hand(landmarks, handedness_label):
    """Determine if the detected hand is showing its back (vs. palm) in image coords."""
    wrist = landmarks[0]
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]

    v1x, v1y = index_mcp.x - wrist.x, index_mcp.y - wrist.y
    v2x, v2y = pinky_mcp.x - wrist.x, pinky_mcp.y - wrist.y
    cross_z = v1x * v2y - v1y * v2x

    # In image coordinates (+x right, +y down):
    # Right hand palm facing camera -> cross_z < 0; back facing camera -> cross_z > 0.
    # Left hand is mirrored.
    if handedness_label == "Right":
        return cross_z > 0
    return cross_z < 0


def fingertips_in_box(landmarks, margin=0.05):
    count = 0
    for idx in FINGERTIP_IDS:
        lm = landmarks[idx]
        if margin <= lm.x <= 1.0 - margin and margin <= lm.y <= 1.0 - margin:
            count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path, help="Folder of raw guide-box crop images")
    parser.add_argument("output_dir", type=Path, help="Output folder (creates positive/ and negative/)")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Path to hand_landmarker.task")
    parser.add_argument("--min-handedness", type=float, default=0.85, help="Minimum handedness confidence")
    parser.add_argument("--min-tips", type=int, default=2, help="Minimum fingertips inside the box")
    parser.add_argument("--move", action="store_true", help="Move files instead of copying")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Model not found: {args.model}")

    pos_dir = args.output_dir / "positive"
    neg_dir = args.output_dir / "negative"
    pos_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)

    base_options = python.BaseOptions(model_asset_path=str(args.model))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
    )

    counts = {"positive": 0, "negative": 0, "skipped": 0}
    transfer = shutil.move if args.move else shutil.copy2

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        images = sorted(p for p in args.input_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
        for img_path in images:
            bgr = cv2.imread(str(img_path))
            if bgr is None:
                counts["skipped"] += 1
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(mp_image)

            label = "negative"
            if len(result.hand_landmarks) == 1 and len(result.handedness) == 1:
                hand_info = result.handedness[0][0]
                if hand_info.score >= args.min_handedness:
                    landmarks = result.hand_landmarks[0]
                    if is_back_of_hand(landmarks, hand_info.category_name) and fingertips_in_box(landmarks) >= args.min_tips:
                        label = "positive"

            dest_dir = pos_dir if label == "positive" else neg_dir
            transfer(str(img_path), str(dest_dir / img_path.name))
            counts[label] += 1

    print(
        f"Done. positive={counts['positive']}, negative={counts['negative']}, skipped={counts['skipped']}"
    )


if __name__ == "__main__":
    main()
