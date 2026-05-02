import base64
import io
import math
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, request
from flask_cors import CORS
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw

app = Flask(__name__)
CORS(app)


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "pose_landmarker_full.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)

LANDMARK_NAMES = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
]

POSE_CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
]

EXERCISE_RULES = {
    "overhead-arm-raise": {
        "name": "Overhead Arm Raise",
        "strategy": "upper_body_bilateral",
        "targets": {
            "left_elbow": (160, 190),
            "right_elbow": (160, 190),
            "left_shoulder_raise": (140, 190),
            "right_shoulder_raise": (140, 190),
            "torso_alignment": (155, 190),
        },
        "tips": {
            "left_shoulder_raise": "Raise your left arm slightly higher.",
            "right_shoulder_raise": "Raise your right arm slightly higher.",
            "left_elbow": "Straighten your left elbow more.",
            "right_elbow": "Straighten your right elbow more.",
            "torso_alignment": "Keep your back straighter during the movement.",
        },
    },
    "side-arm-raise": {
        "name": "Side Arm Raise",
        "strategy": "upper_body_bilateral",
        "targets": {
            "left_elbow": (160, 190),
            "right_elbow": (160, 190),
            "left_shoulder_raise": (75, 115),
            "right_shoulder_raise": (75, 115),
            "torso_alignment": (155, 190),
        },
        "tips": {
            "left_shoulder_raise": "Lift your left arm more to the side.",
            "right_shoulder_raise": "Lift your right arm more to the side.",
            "left_elbow": "Keep your left arm straighter.",
            "right_elbow": "Keep your right arm straighter.",
            "torso_alignment": "Avoid leaning and keep your torso upright.",
        },
    },
    "squat-hold": {
        "name": "Squat Hold",
        "strategy": "single_side_lower_body",
        "targets": {
            "knee_angle": (70, 120),
            "hip_flexion": (55, 125),
            "torso_vertical": (125, 175),
        },
        "tips": {
            "knee_angle": "Bend your knees a little more for a balanced squat.",
            "hip_flexion": "Sit your hips back a bit more.",
            "torso_vertical": "Keep your chest lifted and your back steady.",
        },
    },
    "bicep-curl-hold": {
        "name": "Bicep Curl Hold",
        "strategy": "upper_body_bilateral",
        "targets": {
            "left_elbow": (35, 95),
            "right_elbow": (35, 95),
            "left_shoulder_raise": (10, 75),
            "right_shoulder_raise": (10, 75),
            "torso_alignment": (155, 190),
        },
        "tips": {
            "left_elbow": "Bend your left elbow more into the curl position.",
            "right_elbow": "Bend your right elbow more into the curl position.",
            "left_shoulder_raise": "Keep your left upper arm closer to your side.",
            "right_shoulder_raise": "Keep your right upper arm closer to your side.",
            "torso_alignment": "Stand tall and avoid swinging your torso.",
        },
    },
    "front-arm-raise": {
        "name": "Front Arm Raise",
        "strategy": "upper_body_bilateral",
        "targets": {
            "left_elbow": (160, 190),
            "right_elbow": (160, 190),
            "left_shoulder_raise": (70, 120),
            "right_shoulder_raise": (70, 120),
            "torso_alignment": (155, 190),
        },
        "tips": {
            "left_elbow": "Keep your left arm straighter.",
            "right_elbow": "Keep your right arm straighter.",
            "left_shoulder_raise": "Lift your left arm to shoulder height.",
            "right_shoulder_raise": "Lift your right arm to shoulder height.",
            "torso_alignment": "Keep your chest up and avoid leaning.",
        },
    },
    "standing-knee-raise": {
        "name": "Standing Knee Raise",
        "strategy": "single_side_lower_body",
        "targets": {
            "knee_angle": (45, 125),
            "hip_flexion": (45, 95),
            "torso_vertical": (145, 180),
        },
        "tips": {
            "knee_angle": "Lift and bend the working knee a little more.",
            "hip_flexion": "Raise the working thigh higher toward hip level.",
            "torso_vertical": "Stay tall and avoid leaning back.",
        },
    },
    "forward-lunge": {
        "name": "Forward Lunge",
        "strategy": "single_side_lower_body",
        "targets": {
            "knee_angle": (70, 120),
            "hip_flexion": (80, 145),
            "torso_vertical": (130, 180),
        },
        "tips": {
            "knee_angle": "Bend the lead knee a little more for a stronger lunge position.",
            "hip_flexion": "Drop into the lunge slightly more through the hips.",
            "torso_vertical": "Keep your torso stacked and steady over the hips.",
        },
    },
    "shoulder-press-hold": {
        "name": "Shoulder Press Hold",
        "strategy": "upper_body_bilateral",
        "targets": {
            "left_elbow": (70, 130),
            "right_elbow": (70, 130),
            "left_shoulder_raise": (125, 185),
            "right_shoulder_raise": (125, 185),
            "torso_alignment": (155, 190),
        },
        "tips": {
            "left_elbow": "Bring your left elbow into a stronger press position.",
            "right_elbow": "Bring your right elbow into a stronger press position.",
            "left_shoulder_raise": "Press your left arm slightly higher overhead.",
            "right_shoulder_raise": "Press your right arm slightly higher overhead.",
            "torso_alignment": "Keep your trunk upright during the press hold.",
        },
    },
}

landmarker = None


@dataclass
class Point:
    x: float
    y: float
    visibility: float = 1.0


def ensure_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    if MODEL_PATH.exists():
        return
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)


def get_landmarker():
    global landmarker

    if landmarker is not None:
        return landmarker

    ensure_model()
    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=False,
    )
    landmarker = vision.PoseLandmarker.create_from_options(options)
    return landmarker


def calculate_angle(a: Point, b: Point, c: Point) -> float:
    ba = np.array([a.x - b.x, a.y - b.y], dtype=np.float32)
    bc = np.array([c.x - b.x, c.y - b.y], dtype=np.float32)
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator == 0:
        return 0.0
    cosine_angle = np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0)
    return float(math.degrees(math.acos(cosine_angle)))


def get_midpoint(first: Point, second: Point) -> Point:
    return Point(
        x=(first.x + second.x) / 2,
        y=(first.y + second.y) / 2,
        visibility=min(first.visibility, second.visibility),
    )


def extract_points(result, width: int, height: int):
    if not result.pose_landmarks:
        return {}

    pose = result.pose_landmarks[0]
    output = {}
    for index, landmark in enumerate(pose):
        if index >= len(LANDMARK_NAMES):
            break
        output[LANDMARK_NAMES[index]] = Point(
            x=landmark.x * width,
            y=landmark.y * height,
            visibility=getattr(landmark, "visibility", 1.0),
        )
    return output


def points_visible(points, names, threshold=0.35):
    return all(name in points and points[name].visibility >= threshold for name in names)


def compute_angles(points):
    shoulder_mid = get_midpoint(points["left_shoulder"], points["right_shoulder"])
    hip_mid = get_midpoint(points["left_hip"], points["right_hip"])
    knee_mid = get_midpoint(points["left_knee"], points["right_knee"])
    vertical_down = Point(hip_mid.x, hip_mid.y + 100, hip_mid.visibility)

    return {
        "left_elbow": calculate_angle(points["left_shoulder"], points["left_elbow"], points["left_wrist"]),
        "right_elbow": calculate_angle(points["right_shoulder"], points["right_elbow"], points["right_wrist"]),
        "left_knee": calculate_angle(points["left_hip"], points["left_knee"], points["left_ankle"]),
        "right_knee": calculate_angle(points["right_hip"], points["right_knee"], points["right_ankle"]),
        "left_shoulder_raise": calculate_angle(points["left_hip"], points["left_shoulder"], points["left_elbow"]),
        "right_shoulder_raise": calculate_angle(points["right_hip"], points["right_shoulder"], points["right_elbow"]),
        "left_hip_flexion": calculate_angle(points["left_shoulder"], points["left_hip"], points["left_knee"]),
        "right_hip_flexion": calculate_angle(points["right_shoulder"], points["right_hip"], points["right_knee"]),
        "left_torso_vertical": calculate_angle(
            points["left_shoulder"],
            points["left_hip"],
            Point(points["left_hip"].x, points["left_hip"].y + 100, points["left_hip"].visibility),
        ),
        "right_torso_vertical": calculate_angle(
            points["right_shoulder"],
            points["right_hip"],
            Point(points["right_hip"].x, points["right_hip"].y + 100, points["right_hip"].visibility),
        ),
        "torso_alignment": calculate_angle(shoulder_mid, hip_mid, knee_mid),
        "torso_vertical": calculate_angle(shoulder_mid, hip_mid, vertical_down),
    }


def evaluate_exercise(exercise_id: str, angles: dict, preferred_side: str | None = None):
    exercise = EXERCISE_RULES.get(exercise_id, EXERCISE_RULES["overhead-arm-raise"])
    mistakes = []
    suggestions = []
    total_penalty = 0.0
    metrics = exercise["targets"]
    strategy = exercise.get("strategy", "upper_body_bilateral")

    if strategy == "single_side_lower_body":
        use_left = preferred_side != "right"
        metrics_to_check = {
            "knee_angle": angles["left_knee"] if use_left else angles["right_knee"],
            "hip_flexion": angles["left_hip_flexion"] if use_left else angles["right_hip_flexion"],
            "torso_vertical": angles["left_torso_vertical"] if use_left else angles["right_torso_vertical"],
        }
    else:
        metrics_to_check = {metric_name: angles.get(metric_name) for metric_name in metrics}

    for metric_name, (lower, upper) in metrics.items():
        value = metrics_to_check.get(metric_name)
        if value is None:
            mistakes.append(f"Could not measure {metric_name.replace('_', ' ')} reliably.")
            suggestions.append("Use a full-body image with good lighting and a clear side/front view.")
            total_penalty += 25
            continue

        if lower <= value <= upper:
            continue

        deviation = lower - value if value < lower else value - upper
        total_penalty += deviation
        mistakes.append(
            f"{metric_name.replace('_', ' ').title()} is outside the ideal range ({lower}°-{upper}°)."
        )
        suggestions.append(exercise["tips"].get(metric_name, f"Adjust {metric_name.replace('_', ' ')}."))

    score = max(0.0, 100.0 - total_penalty * 0.9)

    if not suggestions:
        suggestions.append("Great posture. Maintain the same alignment.")

    if not mistakes:
        mistakes.append("No major posture issues detected.")

    unique_suggestions = list(dict.fromkeys(suggestions))
    return score, mistakes, unique_suggestions, exercise["name"]


def build_display_angles(exercise_id: str, angles: dict, preferred_side: str | None = None):
    exercise = EXERCISE_RULES.get(exercise_id, EXERCISE_RULES["overhead-arm-raise"])
    strategy = exercise.get("strategy", "upper_body_bilateral")

    if strategy == "single_side_lower_body":
        side = "left" if preferred_side != "right" else "right"
        return {
            "knee_angle": angles[f"{side}_knee"],
            "hip_flexion": angles[f"{side}_hip_flexion"],
            "torso_vertical": angles[f"{side}_torso_vertical"],
        }

    if strategy == "upper_body_bilateral":
        return {
            "left_elbow": angles["left_elbow"],
            "right_elbow": angles["right_elbow"],
            "left_shoulder_raise": angles["left_shoulder_raise"],
            "right_shoulder_raise": angles["right_shoulder_raise"],
            "torso_alignment": angles["torso_alignment"],
        }

    return angles


def draw_pose_overlay(image: Image.Image, points: dict):
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)

    for start_name, end_name in POSE_CONNECTIONS:
        if start_name in points and end_name in points:
            start = points[start_name]
            end = points[end_name]
            draw.line((start.x, start.y, end.x, end.y), fill=(21, 157, 187), width=5)

    for point in points.values():
        if point.visibility < 0.35:
            continue
        radius = 6
        draw.ellipse(
            (point.x - radius, point.y - radius, point.x + radius, point.y + radius),
            fill=(255, 122, 69),
        )

    return canvas


def image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def validate_required_landmarks(exercise_id: str, points: dict):
    exercise = EXERCISE_RULES.get(exercise_id, EXERCISE_RULES["overhead-arm-raise"])
    strategy = exercise.get("strategy", "upper_body_bilateral")

    if strategy == "single_side_lower_body":
        left_side = ["left_shoulder", "left_hip", "left_knee", "left_ankle"]
        right_side = ["right_shoulder", "right_hip", "right_knee", "right_ankle"]
        return points_visible(points, left_side) or points_visible(points, right_side)
    else:
        names = [
            "left_shoulder",
            "right_shoulder",
            "left_hip",
            "right_hip",
            "left_elbow",
            "right_elbow",
            "left_wrist",
            "right_wrist",
        ]
        return points_visible(points, names)


def choose_best_side(points: dict):
    left_names = ["left_shoulder", "left_hip", "left_knee", "left_ankle"]
    right_names = ["right_shoulder", "right_hip", "right_knee", "right_ankle"]

    left_score = sum(points[name].visibility for name in left_names if name in points)
    right_score = sum(points[name].visibility for name in right_names if name in points)
    return "left" if left_score >= right_score else "right"


@app.get("/health")
def health_check():
    try:
        ensure_model()
        model_ready = MODEL_PATH.exists()
        return jsonify({"ok": True, "service": "ai-service", "modelReady": model_ready})
    except Exception as error:
        return jsonify({"ok": False, "service": "ai-service", "modelReady": False, "details": str(error)}), 500


@app.post("/analyze")
def analyze():
    uploaded_file = request.files.get("image")
    exercise_id = request.form.get("exerciseId", "overhead-arm-raise")

    if uploaded_file is None:
        return jsonify({"message": "Image is required."}), 400

    try:
        image = Image.open(uploaded_file.stream).convert("RGB")
        np_image = np.array(image)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np_image)
        result = get_landmarker().detect(mp_image)
    except Exception as error:
        return (
            jsonify(
                {
                    "message": "Failed to run real pose detection.",
                    "details": str(error),
                }
            ),
            500,
        )

    if not result.pose_landmarks:
        return (
            jsonify(
                {
                    "message": "No pose detected in the image.",
                    "details": "Use a clear full-body image with better lighting and distance.",
                }
            ),
            422,
        )

    width, height = image.size
    points = extract_points(result, width, height)

    if not validate_required_landmarks(exercise_id, points):
        return (
            jsonify(
                {
                    "message": "Pose landmarks were detected, but not reliably enough for this exercise.",
                    "details": "Try a clearer full-body front or side view with joints fully visible.",
                }
            ),
            422,
        )

    angles = compute_angles(points)
    preferred_side = choose_best_side(points) if exercise_id == "squat-hold" else None
    score, mistakes, suggestions, exercise_name = evaluate_exercise(exercise_id, angles, preferred_side)
    display_angles = build_display_angles(exercise_id, angles, preferred_side)
    annotated = draw_pose_overlay(image, points)

    return jsonify(
        {
            "exerciseName": exercise_name,
            "mode": "pose-detected",
            "score": score,
            "angles": angles,
            "displayAngles": display_angles,
            "mistakes": mistakes,
            "suggestions": suggestions,
            "annotatedImageBase64": image_to_base64(annotated),
        }
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5050"))
    # app.run(host="127.0.0.1", port=port, debug=False)
    app.run(host="0.0.0.0", port=port)
