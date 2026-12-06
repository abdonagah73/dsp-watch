"""Unit and integration tests for Guardian Fall Detection & HAR pipeline."""

from __future__ import annotations

import sqlite3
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
from backend.sensor import SensorManager, parse_serial_line
from backend.simulator import DemoWaveformGenerator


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


def test_parse_serial_line_cases() -> None:
    """parse_serial_line handles CSV samples, ESP32 status/error lines, and malformed text."""
    kind, payload = parse_serial_line("0.12,-0.05,0.99,0.01,-0.02,0.03\n")
    assert kind == "sample"
    assert payload == pytest.approx([0.12, -0.05, 0.99, 0.01, -0.02, 0.03])

    assert parse_serial_line("INFO,MPU6050_READY,ADDR=0x68") == ("ignore", None)
    assert parse_serial_line("ax,ay,az,gx,gy,gz") == ("ignore", None)
    assert parse_serial_line("   ") == ("ignore", None)
    assert parse_serial_line("1.0,2.0,bad,0,0,0") == ("ignore", None)
    assert parse_serial_line("1.0,2.0,3.0") == ("ignore", None)
    assert parse_serial_line("nan,0,0,0,0,0") == ("ignore", None)
    assert parse_serial_line("ERR,MPU6050_DISCONNECTED") == ("error", "ERR,MPU6050_DISCONNECTED")


def test_demo_waveform_generator_scenarios() -> None:
    """DemoWaveformGenerator emits valid finite 6-axis frames across scenarios."""
    gen = DemoWaveformGenerator(seed=7)
    for sc in ("auto", "walking", "standing", "sitting", "laying", "fall"):
        gen.set_scenario(sc)
        sample = gen.next_sample()
        assert len(sample) == 6
        assert all(np.isfinite(v) for v in sample)

    with pytest.raises(ValueError):
        gen.set_scenario("invalid_scenario")


def test_database_closes_connections_and_wal(tmp_path: Path) -> None:
    """SQLite uses WAL mode, closes connections cleanly, and retrieves newest first."""
    db_file = tmp_path / "guardian_test.db"
    init_db(db_file)

    with sqlite3.connect(str(db_file)) as check_conn:
        mode = check_conn.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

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
    """Loaded activity & fall models predict cleanly, debounce, and honor acknowledge."""
    engine = PredictionEngine(fall_cooldown_seconds=10.0)
    status = engine.get_model_status()
    assert status["activity_model_loaded"] is True

    standing_win = np.tile([1.0, -0.16, -0.03, 0.0, 0.0, 0.0], (WINDOW_SIZE, 1))
    res_stand = engine.predict_window(standing_win, mode="DEMO", now_ts=100.0)
    assert res_stand["raw_activity"] in ACTIVITY_LABELS
    assert res_stand["fall_detected"] is False
    assert res_stand["fall_status"] == "Normal"

    fall_win = _make_synthetic_fall_window()
    res_f1 = engine.predict_window(fall_win, mode="DEMO", now_ts=120.0)
    assert res_f1["fall_detected"] is True
    assert res_f1["is_new_alert"] is True
    assert res_f1["fall_status"] == "Possible Fall Detected"

    res_f2 = engine.predict_window(fall_win, mode="DEMO", now_ts=121.0)
    assert res_f2["fall_detected"] is True
    assert res_f2["is_new_alert"] is False

    # Acknowledge suppresses banner for lingering frames within cooldown
    ack = engine.acknowledge_fall(now_ts=121.5)
    assert ack["active_fall_alert"] is False
    assert ack["fall_status"] == "Normal"

    res_lingering = engine.predict_window(fall_win, mode="DEMO", now_ts=123.0)
    assert res_lingering["fall_status"] == "Normal"
    assert res_lingering["is_new_alert"] is False

    # After cooldown expires, a subsequent fall triggers a new alert cleanly
    res_new = engine.predict_window(fall_win, mode="DEMO", now_ts=135.0)
    assert res_new["is_new_alert"] is True
    assert res_new["fall_status"] == "Possible Fall Detected"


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


def test_fastapi_endpoints_and_websocket(tmp_path: Path) -> None:
    """FastAPI REST endpoints, modular static JS assets, and /ws respond cleanly."""
    app = create_app(db_path=tmp_path / "api_test.db", start_worker=False)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "Guardian" in r_idx.text

        for asset in (
            "/static/style.css",
            "/static/js/app.js",
            "/static/js/api.js",
            "/static/js/chart.js",
            "/static/js/ui.js",
        ):
            r_asset = client.get(asset)
            assert r_asset.status_code == 200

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

        with client.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            assert msg["type"] == "telemetry"
            assert "reading" in msg
            assert "prediction" in msg
            assert "status" in msg
