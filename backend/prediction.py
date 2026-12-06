"""Inference engine for Guardian Activity Recognition and Fall Detection."""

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

from backend.config import FALL_COOLDOWN_SECONDS, MODELS_DIR
from backend.preprocessing import (
    ACTIVITY_LABELS,
    LIVE_PREDICT_STRIDE,
    SAMPLING_RATE,
    WINDOW_SIZE,
    compute_biomechanical_fall_score,
    extract_features,
)


class PredictionEngine:
    """Thread-safe sliding-window predictor with fall alert debouncing."""

    def __init__(
        self,
        models_dir: Path | str = MODELS_DIR,
        fall_cooldown_seconds: float = FALL_COOLDOWN_SECONDS,
        auto_load: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.reports_dir = self.models_dir / "reports"
        self.fall_cooldown_seconds = float(fall_cooldown_seconds)
        self._lock = threading.Lock()
        self._models_loaded = False

        self.buffer: deque[list[float]] = deque(maxlen=WINDOW_SIZE)
        self.samples_since_predict: int = 0

        self.activity_model: Any = None
        self.activity_scaler: Any = None
        self.preprocessing_meta: dict[str, Any] = {}
        self.activity_labels: list[str] = list(ACTIVITY_LABELS)

        self.fall_model: Any = None
        self.fall_scaler: Any = None
        self.fall_threshold: float = 0.5
        self.activity_model_name: str = "Not Loaded"
        self.fall_model_name: str = "Biomechanical 3-Phase Detector"
        self.fall_model_type: str = "biomechanical"

        self.last_fall_alert_ts: float = -1e9
        self.dismissed_until_ts: float = -1e9
        self.active_fall_alert: bool = False
        self.latest_prediction: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "activity": "Initializing",
            "raw_activity": "Initializing",
            "confidence": 0.0,
            "fall_detected": False,
            "fall_status": "Normal",
            "fall_probability": 0.0,
            "is_new_alert": False,
            "active_fall_alert": False,
            "buffer_fill": 0,
            "window_size": WINDOW_SIZE,
            "simulated": True,
            "mode": "DEMO",
        }

        if auto_load:
            self.load_models()

    def load_models(self) -> None:
        """Load saved activity and optional fall models from models_dir."""
        with self._lock:
            act_path = self.models_dir / "activity_model.pkl"
            scaler_path = self.models_dir / "scaler.pkl"
            prep_path = self.models_dir / "preprocessing.pkl"

            if act_path.exists() and scaler_path.exists():
                self.activity_model = joblib.load(act_path)
                self.activity_scaler = joblib.load(scaler_path)
                if prep_path.exists():
                    self.preprocessing_meta = joblib.load(prep_path)
                    self.activity_labels = list(
                        self.preprocessing_meta.get("activity_labels", ACTIVITY_LABELS)
                    )
                    self.activity_model_name = str(
                        self.preprocessing_meta.get(
                            "best_model_name", type(self.activity_model).__name__
                        )
                    )
                else:
                    self.activity_model_name = type(self.activity_model).__name__

            fall_path = self.models_dir / "fall_model.pkl"
            fall_scaler_path = self.models_dir / "fall_scaler.pkl"
            fall_report_path = self.reports_dir / "fall_comparison.json"

            if fall_path.exists() and fall_scaler_path.exists():
                self.fall_model = joblib.load(fall_path)
                self.fall_scaler = joblib.load(fall_scaler_path)
                self.fall_model_type = "ml"
                self.fall_model_name = type(self.fall_model).__name__
                if fall_report_path.exists():
                    try:
                        rep = json.loads(fall_report_path.read_text(encoding="utf-8"))
                        self.fall_model_name = str(
                            rep.get("selected_model", self.fall_model_name)
                        )
                        self.fall_threshold = float(rep.get("fall_threshold", 0.5))
                    except (OSError, json.JSONDecodeError, ValueError):
                        pass

            self._models_loaded = True

    def ensure_loaded(self) -> None:
        if not self._models_loaded:
            self.load_models()

    def reset_buffer(self) -> None:
        with self._lock:
            self.buffer.clear()
            self.samples_since_predict = 0

    def acknowledge_fall(self, now_ts: float | None = None) -> dict[str, Any]:
        """Clear the active fall banner and suppress lingering frames for cooldown."""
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
        mode: str = "DEMO",
        now_ts: float | None = None,
    ) -> dict[str, Any] | None:
        """Append one 6-axis sample; run inference every LIVE_PREDICT_STRIDE once full."""
        vals = [float(v) for v in sample[:6]]
        with self._lock:
            self.buffer.append(vals)
            self.samples_since_predict += 1
            buf_len = len(self.buffer)
            self.latest_prediction["buffer_fill"] = buf_len
            self.latest_prediction["mode"] = mode
            self.latest_prediction["simulated"] = mode == "DEMO"

            if buf_len < WINDOW_SIZE or self.samples_since_predict < LIVE_PREDICT_STRIDE:
                return None

            self.samples_since_predict = 0
            window = np.asarray(self.buffer, dtype=np.float64)

        return self.predict_window(window, mode=mode, now_ts=now_ts)

    def predict_window(
        self,
        window: np.ndarray,
        *,
        mode: str = "DEMO",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Run activity + fall inference on a (128, 6) window and apply fall debouncing."""
        self.ensure_loaded()
        ts = float(now_ts if now_ts is not None else time.monotonic())
        feats = extract_features(window).reshape(1, -1)

        # 1. Activity prediction
        raw_activity = "Unknown"
        confidence = 0.0
        if self.activity_model is not None and self.activity_scaler is not None:
            scaled = self.activity_scaler.transform(feats)
            if hasattr(self.activity_model, "predict_proba"):
                probs = self.activity_model.predict_proba(scaled)[0]
                idx = int(np.argmax(probs))
                confidence = float(probs[idx])
            else:
                idx = int(self.activity_model.predict(scaled)[0])
                confidence = 1.0
            raw_activity = (
                self.activity_labels[idx]
                if 0 <= idx < len(self.activity_labels)
                else str(idx)
            )

        # 2. Fall detection (SisFall ML model if present, else biomechanical detector)
        bio = compute_biomechanical_fall_score(window)
        if self.fall_model is not None and self.fall_scaler is not None:
            fall_scaled = self.fall_scaler.transform(feats)
            if hasattr(self.fall_model, "predict_proba"):
                fall_prob = float(self.fall_model.predict_proba(fall_scaled)[0][1])
                fall_detected = bool(fall_prob >= self.fall_threshold)
            else:
                pred = int(self.fall_model.predict(fall_scaled)[0])
                fall_prob = 1.0 if pred == 1 else 0.0
                fall_detected = bool(pred == 1)
        else:
            fall_prob = float(bio["fall_probability"])
            fall_detected = bool(bio["fall_detected"])

        # 3. Single-event fall debouncing + acknowledge suppression
        with self._lock:
            is_new_alert = False
            is_dismissed = ts < self.dismissed_until_ts
            if fall_detected and not is_dismissed:
                if (ts - self.last_fall_alert_ts) >= self.fall_cooldown_seconds:
                    is_new_alert = True
                    self.last_fall_alert_ts = ts
                    self.active_fall_alert = True

            display_activity = "Falling" if fall_detected else raw_activity
            display_confidence = fall_prob if fall_detected else confidence
            alert_visible = bool((fall_detected and not is_dismissed) or self.active_fall_alert)

            result: dict[str, Any] = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "activity": display_activity,
                "raw_activity": raw_activity,
                "confidence": round(display_confidence, 4),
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
                "mode": mode,
                "simulated": mode == "DEMO",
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
