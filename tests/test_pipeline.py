"""Unit and integration tests for Guardian Fall Detection & HAR pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.database import clear_history, get_recent_history, init_db, log_prediction
from backend.main import create_app
from backend.prediction import PredictionEngine
from backend.preprocessing import (
    ACTIVITY_LABELS,
    AXIS_NAMES,
    FEATURE_NAMES,
    SAMPLING_RATE,
    WINDOW_SIZE,
    compute_biomechanical_fall_score,
    extract_batch_features,
    extract_features,
)
from backend.sensor import SensorManager


def _make_synthetic_fall_window() -> np.ndarray:
    """Create a 128x6 window with upright walk -> free-fall -> impact -> laying."""
    win = np.zeros((WINDOW_SIZE, 6), dtype=np.float64)
    win[:35, 2] = 1.0
    win[35:50, 2] = 0.20
    win[50:56, 0] = 3.1
    win[50:56, 1] = 2.1
    win[50:56, 2] = 2.4
    win[47:58, 3] = 5.5
    win[47:58, 4] = -4.2
    win[56:, 0] = 0.08
    win[56:, 1] = 0.96
    win[56:, 2] = 0.12
    return win


def test_extract_features_shape_and_finiteness() -> None:
    """extract_features returns a 105-element finite float64 vector."""
    assert len(FEATURE_NAMES) == 105
    assert len(AXIS_NAMES) == 6
    assert len(ACTIVITY_LABELS) == 6

    t = np.linspace(0, WINDOW_SIZE / SAMPLING_RATE, WINDOW_SIZE, endpoint=False)
    sinusoid = np.column_stack([
        0.1 * np.sin(2 * np.pi * 1.5 * t),
        0.1 * np.cos(2 * np.pi * 1.5 * t),
        1.0 + 0.15 * np.sin(2 * np.pi * 3.0 * t),
        0.4 * np.sin(2 * np.pi * 1.5 * t),
        0.3 * np.cos(2 * np.pi * 1.5 * t),
        0.2 * np.sin(2 * np.pi * 2.0 * t),
    ])
    zeros = np.zeros((WINDOW_SIZE, 6), dtype=np.float64)
    constant = np.tile([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], (WINDOW_SIZE, 1))

    for arr in (sinusoid, zeros, constant):
        feats = extract_features(arr)
        assert feats.shape == (105,)
        assert feats.dtype == np.float64
        assert np.all(np.isfinite(feats))

    batch = extract_batch_features(np.stack([sinusoid, zeros, constant]))
    assert batch.shape == (3, 105)
    assert np.all(np.isfinite(batch))


def test_extract_features_invalid_shape_raises() -> None:
    """Wrong window dimensions raise a clear ValueError."""
    with pytest.raises(ValueError):
        extract_features(np.zeros((64, 6)))
    with pytest.raises(ValueError):
        extract_features(np.zeros((WINDOW_SIZE, 3)))


def test_tilt_change_and_biomechanical_fall_score() -> None:
    """Upright stillness is non-fall; free-fall + impact + 90-deg tilt + stillness triggers fall."""
    stationary = np.tile([0.0, 0.0, 1.0, 0.01, -0.01, 0.0], (WINDOW_SIZE, 1))
    norm_res = compute_biomechanical_fall_score(stationary)
    assert norm_res["fall_detected"] is False
    assert norm_res["tilt_change_deg"] < 5.0

    fall_res = compute_biomechanical_fall_score(_make_synthetic_fall_window())
    assert fall_res["tilt_change_deg"] > 50.0
    assert fall_res["peak_g"] > 2.5
    assert fall_res["min_g"] < 0.6
    assert fall_res["fall_detected"] is True
    assert fall_res["fall_probability"] >= 0.65


def test_database_logging_and_history(tmp_path: Path) -> None:
    """SQLite database initializes, logs predictions, retrieves newest first, and clears."""
    db_file = tmp_path / "guardian_test.db"
    init_db(db_file)
    log_prediction(
        timestamp="2026-12-06T12:00:00+00:00",
        activity="Walking",
        confidence=0.92,
        fall_detected=False,
        fall_probability=0.05,
        is_alert_event=False,
        mode="DEMO",
        db_path=db_file,
    )
    log_prediction(
        timestamp="2026-12-06T12:00:05+00:00",
        activity="Falling",
        confidence=0.97,
        fall_detected=True,
        fall_probability=0.97,
        is_alert_event=True,
        mode="LIVE",
        db_path=db_file,
    )

    items = get_recent_history(limit=10, db_path=db_file)
    assert len(items) == 2
    assert items[0]["activity"] == "Falling"
    assert items[0]["fall_detected"] is True
    assert items[0]["simulated"] is False
    assert items[1]["activity"] == "Walking"
    assert items[1]["simulated"] is True

    clear_history(db_file)
    assert get_recent_history(limit=10, db_path=db_file) == []


def test_saved_models_and_fall_debouncing() -> None:
    """Loaded activity & fall models predict cleanly and debounce consecutive fall windows."""
    engine = PredictionEngine()
    status = engine.get_model_status()
    assert status["activity_model_loaded"] is True

    # Standing upright window should not trigger a fall
    standing_win = np.tile([1.0, -0.16, -0.03, 0.0, 0.0, 0.0], (WINDOW_SIZE, 1))
    res_stand = engine.predict_window(standing_win, mode="DEMO", now_ts=100.0)
    assert res_stand["raw_activity"] in ACTIVITY_LABELS
    assert res_stand["fall_detected"] is False
    assert res_stand["fall_status"] == "Normal"

    # Two consecutive fall windows within 10s cooldown -> 1 new alert, 2nd suppressed
    fall_win = _make_synthetic_fall_window()
    res_f1 = engine.predict_window(fall_win, mode="DEMO", now_ts=120.0)
    assert res_f1["fall_detected"] is True
    assert res_f1["is_new_alert"] is True
    assert res_f1["fall_status"] == "Possible Fall Detected"

    res_f2 = engine.predict_window(fall_win, mode="DEMO", now_ts=121.0)
    assert res_f2["fall_detected"] is True
    assert res_f2["is_new_alert"] is False

    ack = engine.acknowledge_fall()
    assert ack["active_fall_alert"] is False


def test_demo_fall_scenario_triggers_prediction_engine() -> None:
    """DEMO simulated 'fall' waveform genuinely triggers fall detection in PredictionEngine."""
    sensor = SensorManager()
    engine = PredictionEngine()
    sensor.set_demo_scenario("fall")

    preds = []
    for i in range(180):
        r = sensor.read_next_sample()
        assert r is not None
        assert r["simulated"] is True
        p = engine.add_sample(
            [r["ax"], r["ay"], r["az"], r["gx"], r["gy"], r["gz"]],
            mode=r["mode"],
            now_ts=10.0 + i * 0.02,
        )
        if p is not None:
            preds.append(p)

    assert len(preds) >= 2
    assert any(p["fall_detected"] for p in preds), (
        f"Expected simulated fall scenario to trigger fall_detected=True, got {preds}"
    )


def test_fastapi_endpoints(tmp_path: Path) -> None:
    """FastAPI REST endpoints and dashboard route respond with valid schemas."""
    app = create_app(db_path=tmp_path / "api_test.db", start_worker=False)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "Guardian" in r_idx.text

        r_status = client.get("/api/status")
        assert r_status.status_code == 200
        s_json = r_status.json()
        assert s_json["backend_connected"] is True
        assert s_json["mode"] == "DEMO"
        assert s_json["simulated"] is True
        assert s_json["activity_model_loaded"] is True

        r_read = client.get("/api/current-reading")
        assert r_read.status_code == 200
        assert r_read.json()["simulated"] is True

        r_pred = client.get("/api/prediction")
        assert r_pred.status_code == 200
        assert "fall_status" in r_pred.json()

        r_hist = client.get("/api/history?limit=10")
        assert r_hist.status_code == 200
        assert "items" in r_hist.json()

        r_ports = client.get("/api/ports")
        assert r_ports.status_code == 200
        assert "ports" in r_ports.json()

        r_sc = client.post("/api/demo/scenario", json={"scenario": "walking"})
        assert r_sc.status_code == 200
        assert r_sc.json()["scenario"] == "walking"

        r_bad = client.post("/api/mode", json={"mode": "INVALID"})
        assert r_bad.status_code == 400

        r_ack = client.post("/api/fall/acknowledge")
        assert r_ack.status_code == 200
        assert r_ack.json()["active_fall_alert"] is False
