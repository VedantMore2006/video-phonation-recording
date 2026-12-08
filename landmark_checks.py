"""Stage-specific visibility checks shared by the desktop and Pi recorders."""
from math import atan2, degrees
from zipfile import ZipFile

import cv2
import mediapipe as mp
import numpy as np


FINGERS = ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))


def nail_pose(landmarks, handedness, aspect):
    points = np.array([(point.x * aspect, point.y) for point in landmarks])
    wrist, index, pinky = points[[0, 5, 17]]
    a, b = index - wrist, pinky - wrist
    span = np.linalg.norm(index - pinky)
    if span < 0.045:
        return "Move your hand a little closer."
    # With unmirrored camera frames, a right dorsal hand has positive winding.
    winding = (a[0] * b[1] - a[1] * b[0]) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    if winding * (1 if handedness == "Right" else -1) < 0.12:
        return "Turn the back of your hand toward the camera."
    count = 0
    for base, joint, tip in FINGERS:
        x, y = points[tip]
        proximal = points[joint] - points[base]
        distal = points[tip] - points[joint]
        aligned = proximal @ distal > 0.45 * np.linalg.norm(proximal) * np.linalg.norm(distal)
        if aligned and np.linalg.norm(distal) > 0.12 * span and 0.02 * aspect < x < 0.98 * aspect and 0.02 < y < 0.98:
            count += 1
    if count < 2:
        return "Extend two fingers and keep their tips in frame."
    return "Nail pose detected."


class HandCheck:
    def __init__(self, path, resources):
        self.path = path
        self.resources = resources
        self.detector = None
        self.feedback = "Show one hand, including the wrist and fingertips."
        self.fingertips = []

    def visible(self, rgb):
        if self.detector is None:
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(self.path)),
                num_hands=1, min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
            )
            self.detector = self.resources.enter_context(
                mp.tasks.vision.HandLandmarker.create_from_options(options))
        results = self.detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        self.fingertips = []
        if not results.hand_landmarks:
            self.feedback = "Hand not found. Keep your wrist and fingertips in frame."
            return False
        points = results.hand_landmarks[0]
        self.fingertips = [(points[tip].x, points[tip].y) for _, _, tip in FINGERS]
        hand = results.handedness[0][0] if results.handedness and results.handedness[0] else None
        if not hand or hand.category_name not in ("Left", "Right"):
            self.feedback = "Hand found. Hold the back of your hand steady."
            return False
        self.feedback = nail_pose(points, hand.category_name, rgb.shape[1] / rgb.shape[0])
        return self.feedback == "Nail pose detected."


def face_crop(rgb, detection):
    box = detection.bounding_box
    if min(box.width, box.height) < 24 or len(detection.keypoints) < 2:
        return None
    height, width = rgb.shape[:2]
    left, right = sorted(detection.keypoints[:2], key=lambda point: point.x)
    angle = degrees(atan2((right.y - left.y) * height, (right.x - left.x) * width))
    center = (box.origin_x + box.width / 2, box.origin_y + box.height / 2)
    transform = cv2.getRotationMatrix2D(center, angle, 256 / (1.5 * max(box.width, box.height)))
    transform[:, 2] += np.array((128, 128)) - center
    return cv2.warpAffine(rgb, transform, (256, 256))


class TongueCheck:
    def __init__(self, path, face_detector):
        from ai_edge_litert.interpreter import Interpreter

        self.interpreter_type = Interpreter
        self.path = path
        self.face_detector = face_detector
        self.interpreter = None

    def visible(self, rgb):
        faces = self.face_detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)).detections
        if len(faces) != 1:
            return False
        crop = face_crop(rgb, faces[0])
        if crop is None:
            return False
        if self.interpreter is None:
            with ZipFile(self.path) as bundle:
                model = bundle.read("face_landmarks_detector.tflite")
            self.interpreter = self.interpreter_type(model_content=model, num_threads=1)
            self.interpreter.allocate_tensors()
            self.input = self.interpreter.get_input_details()[0]["index"]
            outputs = {output["name"]: output["index"] for output in self.interpreter.get_output_details()}
            self.presence = outputs["Identity_1"]
            self.tongue = outputs["Identity_2"]
        self.interpreter.set_tensor(self.input, crop[None].astype(np.float32) / 255)
        self.interpreter.invoke()
        presence = self.interpreter.get_tensor(self.presence).item()
        tongue = self.interpreter.get_tensor(self.tongue).item()
        return presence > 0 and tongue >= 0.80
