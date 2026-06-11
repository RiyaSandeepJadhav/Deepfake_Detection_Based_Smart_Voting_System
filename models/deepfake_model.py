from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

try:
    import tensorflow as tf
except Exception:
    tf = None

BASE = Path(__file__).resolve().parent.parent
MODEL_FILE = BASE / "dataset" / "deepfake_model.h5"
WEIGHTS_FILE = BASE / "dataset" / "deepfake_cnn.h5"
CANDIDATE_FILES = [MODEL_FILE, WEIGHTS_FILE]


class DeepfakeDetector:
    def __init__(self, threshold: float = 0.55):
        self.threshold = threshold
        self.using_trained_weights = False
        self.model_loaded = False
        self.loaded_source = "none"
        self.input_size = (128, 128)

        if tf is None:
            self.model = None
            return

        self.model = None

        for file_path in CANDIDATE_FILES:
            if file_path.exists() and self._try_load_full_model(file_path):
                self.loaded_source = f"full_model:{file_path.name}"
                self.model_loaded = True
                self.using_trained_weights = True
                self._update_input_size_from_model()
                return

        self.model = self._build()
        for file_path in CANDIDATE_FILES:
            if file_path.exists() and self._try_load_weights(file_path):
                self.loaded_source = f"weights:{file_path.name}"
                self.model_loaded = True
                self.using_trained_weights = True
                return

        self._bootstrap_weights()
        self.model_loaded = True
        self.loaded_source = "bootstrap_initialized"

    def _build(self):
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(128, 128, 3)),
                tf.keras.layers.Conv2D(32, 3, activation="relu"),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Conv2D(64, 3, activation="relu"),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Conv2D(128, 3, activation="relu"),
                tf.keras.layers.MaxPooling2D(),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(128, activation="relu"),
                tf.keras.layers.Dropout(0.3),
                tf.keras.layers.Dense(1, activation="sigmoid"),
            ]
        )
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        return model

    def _try_load_full_model(self, file_path: Path) -> bool:
        try:
            model = tf.keras.models.load_model(str(file_path), compile=False)
            self.model = model
            return True
        except Exception:
            return False

    def _try_load_weights(self, file_path: Path) -> bool:
        try:
            self.model.load_weights(str(file_path))
            return True
        except Exception:
            return False

    def _update_input_size_from_model(self) -> None:
        try:
            shape = self.model.input_shape
            if isinstance(shape, list):
                shape = shape[0]
            h = shape[1]
            w = shape[2]
            if isinstance(h, int) and isinstance(w, int) and h > 0 and w > 0:
                self.input_size = (w, h)
        except Exception:
            self.input_size = (128, 128)

    def _bootstrap_weights(self):
        WEIGHTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.model.save_weights(str(WEIGHTS_FILE))
        except Exception:
            pass

    def _prep(self, img):
        x = cv2.resize(img, self.input_size).astype(np.float32) / 255.0
        return np.expand_dims(x, 0)

    def _heur(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sat_std = float(np.std(hsv[:, :, 1]))
        texture_risk = np.clip((120.0 - lap) / 120.0, 0.0, 1.0)
        color_risk = np.clip((35.0 - sat_std) / 35.0, 0.0, 1.0)
        return float(np.clip(0.65 * texture_risk + 0.35 * color_risk, 0.0, 1.0))

    def predict_fake_probability(self, image) -> float:
        if image is None or image.size == 0:
            return 0.99

        heur_prob = self._heur(image)
        if self.model is not None and self.model_loaded:
            try:
                model_prob = float(self.model.predict(self._prep(image), verbose=0)[0][0])
                return float(np.clip(0.35 * heur_prob + 0.65 * model_prob, 0.0, 1.0))
            except Exception:
                return heur_prob

        return heur_prob

    def detect_image_fake(self, image):
        prob = self.predict_fake_probability(image)
        pred = "Deepfake" if prob >= self.threshold else "Real"
        conf = prob if pred == "Deepfake" else 1.0 - prob
        return {
            "prediction": pred,
            "confidence": round(float(conf), 4),
            "source": "model_plus_heuristic" if self.model is not None else "heuristic_fallback",
            "trained_weights": bool(self.using_trained_weights),
            "loaded_source": self.loaded_source,
        }

    def detect_video_fake(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return {
                "prediction": "Deepfake",
                "confidence": 0.99,
                "source": "invalid_video",
                "loaded_source": self.loaded_source,
                "trained_weights": bool(self.using_trained_weights),
            }

        probs, idx = [], 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if idx % 5:
                continue

            probs.append(self.predict_fake_probability(frame))
            if len(probs) >= 20:
                break

        cap.release()

        if not probs:
            return {
                "prediction": "Deepfake",
                "confidence": 0.99,
                "source": "empty_video",
                "loaded_source": self.loaded_source,
                "trained_weights": bool(self.using_trained_weights),
            }

        avg = float(np.mean(probs))
        pred = "Deepfake" if avg >= self.threshold else "Real"
        conf = avg if pred == "Deepfake" else 1.0 - avg
        return {
            "prediction": pred,
            "confidence": round(float(conf), 4),
            "source": "video_aggregated",
            "trained_weights": bool(self.using_trained_weights),
            "loaded_source": self.loaded_source,
        }


_detector = DeepfakeDetector()


def detect_image_fake(image):
    return _detector.detect_image_fake(image)


def detect_video_fake(video_path):
    return _detector.detect_video_fake(video_path)


def predict_fake_probability(image):
    return _detector.predict_fake_probability(image)


def get_detector_status():
    return {
        "trained_weights": bool(_detector.using_trained_weights),
        "model_loaded": bool(_detector.model_loaded),
        "loaded_source": _detector.loaded_source,
        "threshold": float(_detector.threshold),
    }
