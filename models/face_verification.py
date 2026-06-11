from __future__ import annotations

from typing import Tuple

import cv2
import face_recognition
import numpy as np


def _largest_face(locations):
    return max(locations, key=lambda loc: max(0, loc[2] - loc[0]) * max(0, loc[1] - loc[3]))


def _distance(p1, p2) -> float:
    p1 = np.array(p1, dtype=np.float32)
    p2 = np.array(p2, dtype=np.float32)
    return float(np.linalg.norm(p1 - p2))


def _eye_aspect_ratio(eye_points) -> float:
    if len(eye_points) != 6:
        return 0.0

    a = _distance(eye_points[1], eye_points[5])
    b = _distance(eye_points[2], eye_points[4])
    c = _distance(eye_points[0], eye_points[3])
    if c < 1e-6:
        return 0.0
    return float((a + b) / (2.0 * c))


def _count_blinks(ear_values, close_threshold: float = 0.19, open_threshold: float = 0.24) -> int:
    state = "open"
    blink_count = 0
    for ear in ear_values:
        if state == "open" and ear < close_threshold:
            state = "closed"
        elif state == "closed" and ear > open_threshold:
            blink_count += 1
            state = "open"
    return int(blink_count)


def _blink_event_indices(ear_values, close_threshold: float = 0.19, open_threshold: float = 0.24) -> list[int]:
    state = "open"
    indices: list[int] = []
    for idx, ear in enumerate(ear_values):
        if state == "open" and ear < close_threshold:
            state = "closed"
        elif state == "closed" and ear > open_threshold:
            indices.append(int(idx))
            state = "open"
    return indices


def _blink_event_indices_lr(
    left_ears: list[float],
    right_ears: list[float],
    close_threshold: float = 0.19,
    open_threshold: float = 0.24,
    min_closed_frames: int = 1,
) -> list[int]:
    """
    More robust blink detection for anti-spoofing:
    - Require BOTH eyes to be closed for >= min_closed_frames consecutive frames.
    - Count a blink when BOTH eyes reopen.

    This reduces false "blink" events caused by landmark jitter on phone photos/videos.
    """

    n = min(len(left_ears), len(right_ears))
    if n <= 0:
        return []

    state = "open"
    closed_run = 0
    indices: list[int] = []

    for idx in range(n):
        le = float(left_ears[idx])
        re = float(right_ears[idx])
        both_closed = bool(le < close_threshold and re < close_threshold)
        both_open = bool(le > open_threshold and re > open_threshold)

        if state == "open":
            if both_closed:
                state = "closed"
                closed_run = 1
            continue

        # state == "closed"
        if both_closed:
            closed_run += 1
            continue

        if both_open:
            if closed_run >= int(max(1, min_closed_frames)):
                indices.append(int(idx))
            state = "open"
            closed_run = 0

    return indices



def _to_rgb_image(image_input) -> np.ndarray:
    if isinstance(image_input, str):
        return face_recognition.load_image_file(image_input)

    if isinstance(image_input, np.ndarray):
        if image_input.ndim == 2:
            return cv2.cvtColor(image_input, cv2.COLOR_GRAY2RGB)
        return cv2.cvtColor(image_input, cv2.COLOR_BGR2RGB)

    raise ValueError("Unsupported image input type for face encoding.")


def _resize_for_speed(frame: np.ndarray, max_width: int = 480) -> np.ndarray:
    if frame is None or frame.size == 0:
        return frame

    height, width = frame.shape[:2]
    if width <= max_width:
        return frame

    scale = max_width / float(max(1, width))
    new_height = max(64, int(height * scale))
    return cv2.resize(frame, (max_width, new_height))


def _extract_frame_features(frame) -> dict | None:
    if frame is None or frame.size == 0:
        return None

    work_frame = _resize_for_speed(frame)
    if work_frame.ndim == 2:
        work_frame = cv2.cvtColor(work_frame, cv2.COLOR_GRAY2BGR)

    rgb = cv2.cvtColor(work_frame, cv2.COLOR_BGR2RGB)
    try:
        locations = face_recognition.face_locations(rgb, number_of_times_to_upsample=0, model="hog")
    except TypeError:
        locations = face_recognition.face_locations(rgb, model="hog")
    if not locations:
        return None

    top, right, bottom, left = _largest_face(locations)
    if bottom <= top or right <= left:
        return None

    landmarks_list = face_recognition.face_landmarks(rgb, [(top, right, bottom, left)])
    if not landmarks_list:
        return None

    landmarks = landmarks_list[0]
    if "left_eye" not in landmarks or "right_eye" not in landmarks or "nose_tip" not in landmarks:
        return None

    left_ear = _eye_aspect_ratio(landmarks["left_eye"])
    right_ear = _eye_aspect_ratio(landmarks["right_eye"])

    left_eye_center_x = float(np.mean(np.array(landmarks["left_eye"])[:, 0]))
    right_eye_center_x = float(np.mean(np.array(landmarks["right_eye"])[:, 0]))
    eye_center_x = (left_eye_center_x + right_eye_center_x) / 2.0
    nose_tip_x = float(np.mean(np.array(landmarks["nose_tip"])[:, 0]))
    face_width = float(max(1, right - left))
    yaw = (nose_tip_x - eye_center_x) / face_width

    smile_ratio = 0.0
    if "top_lip" in landmarks and "bottom_lip" in landmarks and len(landmarks["top_lip"]) >= 7 and len(landmarks["bottom_lip"]) >= 7:
        top_lip = np.array(landmarks["top_lip"], dtype=np.float32)
        bottom_lip = np.array(landmarks["bottom_lip"], dtype=np.float32)
        mouth_width = _distance(top_lip[0], top_lip[6])
        mouth_open = float(np.mean(bottom_lip[:, 1]) - np.mean(top_lip[:, 1]))
        if mouth_width > 1e-6:
            smile_ratio = max(0.0, mouth_open / mouth_width)

    gray = cv2.cvtColor(work_frame, cv2.COLOR_BGR2GRAY)
    y1 = max(0, top)
    y2 = min(gray.shape[0], bottom)
    x1 = max(0, left)
    x2 = min(gray.shape[1], right)
    face_roi = gray[y1:y2, x1:x2]
    if face_roi.size == 0:
        return None

    face_small = cv2.resize(face_roi, (64, 64))
    sharpness = float(cv2.Laplacian(face_small, cv2.CV_64F).var())

    return {
        "ear_left": float(left_ear),
        "ear_right": float(right_ear),
        "ear_avg": float((left_ear + right_ear) / 2.0),
        "yaw": float(yaw),
        "smile_ratio": float(smile_ratio),
        "sharpness": float(sharpness),
        "face_small": face_small,
    }


def encode_face(image_input) -> np.ndarray | None:
    rgb_image = _to_rgb_image(image_input)
    locations = face_recognition.face_locations(rgb_image, model="hog")
    if not locations:
        return None

    encodings = face_recognition.face_encodings(rgb_image, known_face_locations=locations)
    return encodings[0] if encodings else None


def compare_faces(stored_encoding: np.ndarray, live_encoding: np.ndarray) -> Tuple[bool, float]:
    face_distance = float(face_recognition.face_distance([stored_encoding], live_encoding)[0])
    match_score = max(0.0, 1.0 - face_distance)
    is_match = bool(face_distance <= 0.55)
    return is_match, float(match_score)


def evaluate_liveness(frames, min_valid_ratio: float = 0.65):
    if not frames:
        return False, {}, "No live frames received."

    total_frames = len(frames)
    valid_frames = 0
    ear_values = []
    left_ears = []
    right_ears = []
    yaw_values = []
    sharpness_values = []
    motion_values = []
    prev_face = None

    for frame in frames:
        features = _extract_frame_features(frame)
        if not features:
            continue

        ear_values.append(features["ear_avg"])
        left_ears.append(features["ear_left"])
        right_ears.append(features["ear_right"])
        yaw_values.append(features["yaw"])
        sharpness_values.append(features["sharpness"])

        current_face = features["face_small"]
        if prev_face is not None:
            motion_values.append(float(np.mean(cv2.absdiff(current_face, prev_face))))
        prev_face = current_face
        valid_frames += 1

    valid_ratio = (valid_frames / total_frames) if total_frames else 0.0
    ear_range = (max(ear_values) - min(ear_values)) if len(ear_values) >= 2 else 0.0
    yaw_range = (max(yaw_values) - min(yaw_values)) if len(yaw_values) >= 2 else 0.0
    blink_events = _blink_event_indices_lr(left_ears, right_ears)
    blink_count = len(blink_events)
    avg_sharpness = float(np.mean(sharpness_values)) if sharpness_values else 0.0
    avg_motion = float(np.mean(motion_values)) if motion_values else 0.0

    # Do not accept "motion-only" (easy to spoof by moving a phone photo/video).
    # Also do not accept EAR jitter alone; require a real blink or real head turn.
    dynamic_signal = bool(blink_count >= 1 or yaw_range >= 0.12)

    checks = {
        "face_presence": bool(valid_ratio >= min_valid_ratio),
        "dynamic_signal": dynamic_signal,
        "sharpness": bool(avg_sharpness >= 8.0),
    }

    metrics = {
        "total_frames": int(total_frames),
        "valid_frames": int(valid_frames),
        "valid_ratio": round(float(valid_ratio), 4),
        "blink_count": int(blink_count),
        "ear_range": round(float(ear_range), 4),
        "avg_motion": round(float(avg_motion), 4),
        "yaw_range": round(float(yaw_range), 4),
        "avg_sharpness": round(float(avg_sharpness), 4),
        "checks": checks,
    }

    if checks["face_presence"] and checks["dynamic_signal"] and checks["sharpness"]:
        return True, metrics, "Liveness passed."

    reasons = []
    if not checks["face_presence"]:
        reasons.append("keep face fully visible")
    if not checks["dynamic_signal"]:
        reasons.append("blink or make a slight head movement")
    if not checks["sharpness"]:
        reasons.append("improve lighting and camera focus")

    reason_text = "; ".join(reasons) if reasons else "retry"
    return False, metrics, f"Liveness check failed. Please {reason_text}."


def evaluate_challenge(frames, challenge_type: str):
    feature_rows = []
    for frame in frames:
        features = _extract_frame_features(frame)
        if features:
            feature_rows.append(features)

    if len(feature_rows) < 4:
        return False, {"valid_frames": len(feature_rows)}, "Challenge failed: insufficient visible face frames."

    yaw_values = [row["yaw"] for row in feature_rows]
    left_ears = [row["ear_left"] for row in feature_rows]
    right_ears = [row["ear_right"] for row in feature_rows]
    smile_values = [row["smile_ratio"] for row in feature_rows]
    avg_ears = [row["ear_avg"] for row in feature_rows]
    blink_events = _blink_event_indices_lr(left_ears, right_ears)
    blink_count = len(blink_events)

    metrics = {
        "valid_frames": len(feature_rows),
        "yaw_min": round(float(min(yaw_values)), 4),
        "yaw_max": round(float(max(yaw_values)), 4),
        "smile_max": round(float(max(smile_values)), 4),
        "right_ear_min": round(float(min(right_ears)), 4),
        "left_ear_min": round(float(min(left_ears)), 4),
        "blink_count": int(blink_count),
    }

    if challenge_type == "turn_left":
        ok = min(yaw_values) < -0.08 and (max(yaw_values) - min(yaw_values)) > 0.1
        return ok, metrics, "Challenge passed." if ok else "Challenge failed: turn face LEFT more clearly."

    if challenge_type == "turn_right":
        ok = max(yaw_values) > 0.08 and (max(yaw_values) - min(yaw_values)) > 0.1
        return ok, metrics, "Challenge passed." if ok else "Challenge failed: turn face RIGHT more clearly."

    if challenge_type == "right_wink":
        wink = any((r < 0.18 and l > 0.22) for r, l in zip(right_ears, left_ears))
        return wink, metrics, "Challenge passed." if wink else "Challenge failed: close only your RIGHT eye once."

    if challenge_type == "smile":
        ok = max(smile_values) > 0.09
        return ok, metrics, "Challenge passed." if ok else "Challenge failed: smile naturally."

    if challenge_type == "left_right":
        min_yaw = float(min(yaw_values))
        max_yaw = float(max(yaw_values))
        min_idx = int(np.argmin(yaw_values))
        max_idx = int(np.argmax(yaw_values))
        metrics_lr = dict(metrics)
        metrics_lr.update({"yaw_min_index": int(min_idx), "yaw_max_index": int(max_idx)})
        ok = (min_yaw < -0.06) and (max_yaw > 0.06) and ((max_yaw - min_yaw) > 0.13) and (min_idx < max_idx)
        return ok, metrics_lr, "Challenge passed." if ok else "Challenge failed: turn LEFT then RIGHT clearly."
    if challenge_type == "right_left":
        min_yaw = float(min(yaw_values))
        max_yaw = float(max(yaw_values))
        min_idx = int(np.argmin(yaw_values))
        max_idx = int(np.argmax(yaw_values))
        metrics_rl = dict(metrics)
        metrics_rl.update({"yaw_min_index": int(min_idx), "yaw_max_index": int(max_idx)})
        ok = (min_yaw < -0.06) and (max_yaw > 0.06) and ((max_yaw - min_yaw) > 0.13) and (max_idx < min_idx)
        return ok, metrics_rl, "Challenge passed." if ok else "Challenge failed: turn RIGHT then LEFT clearly."

    if challenge_type == "blink_2":
        ok = blink_count >= 2
        return ok, metrics, "Challenge passed." if ok else "Challenge failed: blink TWO times quickly."

    if challenge_type == "left_right_blink":
        min_yaw = float(min(yaw_values))
        max_yaw = float(max(yaw_values))
        min_idx = int(np.argmin(yaw_values))
        max_idx = int(np.argmax(yaw_values))
        yaw_ok = (min_yaw < -0.06) and (max_yaw > 0.06) and ((max_yaw - min_yaw) > 0.13) and (min_idx < max_idx)
        blink_after = bool(any((i > max_idx) for i in blink_events))
        ok = bool(yaw_ok and blink_after)
        metrics_lrb = dict(metrics)
        metrics_lrb.update({"yaw_min_index": int(min_idx), "yaw_max_index": int(max_idx), "blink_count": int(blink_count), "blink_after_move": bool(blink_after)})
        return ok, metrics_lrb, "Challenge passed." if ok else "Challenge failed: turn LEFT then RIGHT, then blink once."

    if challenge_type == "right_left_blink":
        min_yaw = float(min(yaw_values))
        max_yaw = float(max(yaw_values))
        min_idx = int(np.argmin(yaw_values))
        max_idx = int(np.argmax(yaw_values))
        yaw_ok = (min_yaw < -0.06) and (max_yaw > 0.06) and ((max_yaw - min_yaw) > 0.13) and (max_idx < min_idx)
        blink_after = bool(any((i > min_idx) for i in blink_events))
        ok = bool(yaw_ok and blink_after)
        metrics_rlb = dict(metrics)
        metrics_rlb.update({"yaw_min_index": int(min_idx), "yaw_max_index": int(max_idx), "blink_count": int(blink_count), "blink_after_move": bool(blink_after)})
        return ok, metrics_rlb, "Challenge passed." if ok else "Challenge failed: turn RIGHT then LEFT, then blink once."

    if challenge_type == "blink":
        blink_ok = blink_count >= 1
        return blink_ok, metrics, "Challenge passed." if blink_ok else "Challenge failed: blink once."

    return False, metrics, "Challenge type not supported."


def verify_face_match(stored_image_path: str, live_image_array: np.ndarray, threshold: float = 0.55):
    try:
        stored_encoding = encode_face(stored_image_path)
        if stored_encoding is None:
            return False, 0.0, "No detectable face in stored voter image."

        live_encoding = encode_face(live_image_array)
        if live_encoding is None:
            return False, 0.0, "No detectable face in live camera frame."

        face_distance = float(face_recognition.face_distance([stored_encoding], live_encoding)[0])
        match_score = max(0.0, 1.0 - face_distance)
        is_match = bool(face_distance <= threshold)

        message = "Face matched successfully." if is_match else "Face mismatch."
        return is_match, float(match_score), message
    except Exception as exc:  # pragma: no cover
        return False, 0.0, f"Face verification error: {exc}"

