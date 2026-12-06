"""Loads saved final ML models, buffers 128 ESP32 readings, and predicts activity/falls."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from backend.preprocessing import (
    ACTIVITY_LABELS,
    LIVE_PREDICT_STRIDE,
    SAMPLING_RATE,
    WINDOW_SIZE,
    compute_biomechanical_fall_score,
    extract_features,
)

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
FALL_COOLDOWN_SECONDS = 10.0


class PredictionEngine:
    """Sliding-window AI predictor connected directly to models/*.pkl."""

    def __init__(
        self,
        models_dir: Path | str = MODELS_DIR,
        fall_cooldown_seconds: float = FALL_COOLDOWN_SECONDS,
        auto_load: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.fall_cooldown_seconds = float(fall_cooldown_seconds)
        self._lock = threading.Lock()
        self._models_loaded = False

        self.buffer: deque[list[float]] = deque(maxlen=WINDOW_SIZE)
        self.samples_since_predict: int = 0

        self.activity_model: Any = None
        self.activity_scaler: Any = None
        self.activity_labels: list[str] = list(ACTIVITY_LABELS)
        self.activity_model_name: str = "Not Loaded"

        self.fall_model: Any = None
        self.fall_scaler: Any = None
        self.fall_threshold: float = 0.5
        self.fall_model_name: str = "Biomechanical 3-Phase Detector"
        self.fall_model_type: str = "biomechanical"
        self.model_summary: dict[str, Any] = {}

        self.last_fall_alert_ts: float = -1e9
        self.dismissed_until_ts: float = -1e9
        self.active_fall_alert: bool = False
        self.latest_prediction: dict[str, Any] = self._initial_prediction()

        if auto_load:
            self.load_models()

    @staticmethod
    def _initial_prediction() -> dict[str, Any]:
        return {
            "timestamp": None,
            "activity": "Waiting for ESP32",
            "raw_activity": "Waiting for ESP32",
            "confidence": 0.0,
            "fall_detected": False,
            "fall_status": "Normal",
            "fall_probability": 0.0,
            "is_new_alert": False,
            "active_fall_alert": False,
            "buffer_fill": 0,
            "window_size": WINDOW_SIZE,
        }

    def load_models(self) -> None:
        """Load the saved final .pkl models, scalers, and model_summary.json."""
        with self._lock:
            act_path = self.models_dir / "activity_model.pkl"
            scaler_path = self.models_dir / "scaler.pkl"
            prep_path = self.models_dir / "preprocessing.pkl"

            if act_path.exists() and scaler_path.exists():
                self.activity_model = joblib.load(act_path)
                self.activity_scaler = joblib.load(scaler_path)
                if prep_path.exists():
                    meta = joblib.load(prep_path)
                    self.activity_labels = list(meta.get("activity_labels", ACTIVITY_LABELS))
                    self.activity_model_name = str(meta.get("best_model_name", "SVM (RBF)"))
                else:
                    self.activity_model_name = type(self.activity_model).__name__

            fall_path = self.models_dir / "fall_model.pkl"
            fall_scaler_path = self.models_dir / "fall_scaler.pkl"
            fall_report_path = self.models_dir / "reports" / "fall_comparison.json"

            if fall_path.exists() and fall_scaler_path.exists():
                self.fall_model = joblib.load(fall_path)
                self.fall_scaler = joblib.load(fall_scaler_path)
                self.fall_model_type = "ml"
                self.fall_model_name = type(self.fall_model).__name__
                if fall_report_path.exists():
                    try:
                        rep = json.loads(fall_report_path.read_text(encoding="utf-8"))
                        self.fall_model_name = str(rep.get("selected_model", self.fall_model_name))
                        self.fall_threshold = float(rep.get("fall_threshold", 0.5))
                    except (OSError, json.JSONDecodeError, ValueError):
                        pass

            summary_path = self.models_dir / "model_summary.json"
            if summary_path.exists():
                try:
                    self.model_summary = json.loads(summary_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    self.model_summary = {}

            self._models_loaded = True

    def reset_buffer(self) -> None:
        with self._lock:
            self.buffer.clear()
            self.samples_since_predict = 0
            self.latest_prediction = self._initial_prediction()

    def acknowledge_fall(self, now_ts: float | None = None) -> dict[str, Any]:
        """Dismiss the active fall banner and prevent duplicate alerts for the same fall."""
        ts = float(now_ts if now_ts is not None else time.monotonic())
        with self._lock:
            self.active_fall_alert = False
            self.dismissed_until_ts = ts + self.fall_cooldown_seconds
            self.latest_prediction["active_fall_alert"] = False
            self.latest_prediction["fall_status"] = "Normal"
            return dict(self.latest_prediction)

    def add_sample(
        self,
        sample: list[float] | np.ndarray,
        *,
        now_ts: float | None = None,
    ) -> dict[str, Any] | None:
        """Add one ESP32 reading; predict every 25 samples once 128 samples are buffered."""
        vals = [float(v) for v in sample[:6]]
        with self._lock:
            self.buffer.append(vals)
            self.samples_since_predict += 1
            buf_len = len(self.buffer)
            self.latest_prediction["buffer_fill"] = buf_len

            if buf_len < WINDOW_SIZE or self.samples_since_predict < LIVE_PREDICT_STRIDE:
                return None

            self.samples_since_predict = 0
            window = np.asarray(self.buffer, dtype=np.float64)

        return self.predict_window(window, now_ts=now_ts)

    def predict_window(
        self,
        window: np.ndarray,
        *,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Run saved activity + fall models on a (128, 6) window with 10s debouncing."""
        if not self._models_loaded:
            self.load_models()

        ts = float(now_ts if now_ts is not None else time.monotonic())
        feats = extract_features(window).reshape(1, -1)

        raw_activity, confidence = "Unknown", 0.0
        if self.activity_model is not None and self.activity_scaler is not None:
            scaled = self.activity_scaler.transform(feats)
            probs = self.activity_model.predict_proba(scaled)[0]
            idx = int(np.argmax(probs))
            confidence = float(probs[idx])
            raw_activity = self.activity_labels[idx] if idx < len(self.activity_labels) else str(idx)

        bio = compute_biomechanical_fall_score(window)
        if self.fall_model is not None and self.fall_scaler is not None:
            fall_scaled = self.fall_scaler.transform(feats)
            fall_prob = float(self.fall_model.predict_proba(fall_scaled)[0][1])
            fall_detected = bool(fall_prob >= self.fall_threshold)
        else:
            fall_prob = float(bio["fall_probability"])
            fall_detected = bool(bio["fall_detected"])

        with self._lock:
            is_new_alert = False
            is_dismissed = ts < self.dismissed_until_ts
            if fall_detected and not is_dismissed:
                if (ts - self.last_fall_alert_ts) >= self.fall_cooldown_seconds:
                    is_new_alert = True
                    self.last_fall_alert_ts = ts
                    self.active_fall_alert = True

            alert_visible = bool((fall_detected and not is_dismissed) or self.active_fall_alert)
            result = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "activity": "Falling" if fall_detected else raw_activity,
                "raw_activity": raw_activity,
                "confidence": round(fall_prob if fall_detected else confidence, 4),
                "fall_detected": fall_detected,
                "fall_status": "Possible Fall Detected" if alert_visible else "Normal",
                "fall_probability": round(fall_prob, 4),
                "is_new_alert": is_new_alert,
                "active_fall_alert": self.active_fall_alert,
                "peak_g": bio["peak_g"],
                "tilt_change_deg": bio["tilt_change_deg"],
                "buffer_fill": len(self.buffer),
                "window_size": WINDOW_SIZE,
                "sampling_rate": SAMPLING_RATE,
            }
            self.latest_prediction = dict(result)
            return result

    def get_latest_prediction(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.latest_prediction)

    def get_model_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "activity_model_loaded": self.activity_model is not None,
                "activity_model_name": self.activity_model_name,
                "fall_model_loaded": self.fall_model is not None,
                "fall_model_type": self.fall_model_type,
                "fall_model_name": self.fall_model_name,
                "window_size": WINDOW_SIZE,
                "sampling_rate": SAMPLING_RATE,
                "buffer_fill": len(self.buffer),
            }

    def get_model_summary(self) -> dict[str, Any]:
        if not self._models_loaded:
            self.load_models()
        with self._lock:
            return dict(self.model_summary)
