"""FastAPI web server connecting sensors, ML models, SQLite history, and the dashboard."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.database import DEFAULT_DB_PATH, get_recent_history, init_db, log_prediction
from backend.prediction import PredictionEngine
from backend.preprocessing import SAMPLING_RATE
from backend.sensor import SensorManager

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

_env_origins = os.environ.get("GUARDIAN_CORS_ORIGINS", "").strip()
CORS_ORIGINS = (
    [o.strip() for o in _env_origins.split(",") if o.strip()]
    if _env_origins
    else ["http://127.0.0.1:8000", "http://localhost:8000"]
)


class ModeRequest(BaseModel):
    mode: str
    port: str | None = None


class DemoScenarioRequest(BaseModel):
    scenario: str


def _build_status(sensor: SensorManager, engine: PredictionEngine) -> dict[str, Any]:
    return {"backend_connected": True, **sensor.get_status(), **engine.get_model_status()}


def create_app(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    start_worker: bool = True,
) -> FastAPI:
    """Create the Guardian FastAPI app."""
    sensor = SensorManager()
    engine = PredictionEngine(auto_load=False)
    clients: set[WebSocket] = set()

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        init_db(db_path)
        await asyncio.to_thread(engine.load_models)
        task = (
            asyncio.create_task(_telemetry_loop(sensor, engine, clients, db_path))
            if start_worker
            else None
        )
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            sensor.close()

    app = FastAPI(title="Guardian — AI Fall Detection & Activity Monitoring", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=CORS_ORIGINS,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    if FRONTEND_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        return _build_status(sensor, engine)

    @app.get("/api/current-reading")
    def api_current_reading() -> dict[str, Any]:
        return sensor.get_latest_reading()

    @app.get("/api/prediction")
    def api_prediction() -> dict[str, Any]:
        return engine.get_latest_prediction()

    @app.get("/api/history")
    def api_history(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        rows = get_recent_history(limit=limit, db_path=db_path)
        return {"items": rows, "count": len(rows)}

    @app.get("/api/ports")
    def api_ports() -> dict[str, Any]:
        return {"ports": sensor.list_serial_ports()}

    @app.post("/api/mode")
    def api_set_mode(body: ModeRequest) -> dict[str, Any]:
        try:
            sensor.set_mode(body.mode, body.port)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        engine.reset_buffer()
        return _build_status(sensor, engine)

    @app.post("/api/demo/scenario")
    def api_demo_scenario(body: DemoScenarioRequest) -> dict[str, Any]:
        try:
            res = sensor.set_demo_scenario(body.scenario)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        engine.reset_buffer()
        return res

    @app.post("/api/fall/acknowledge")
    def api_acknowledge_fall() -> dict[str, Any]:
        return engine.acknowledge_fall()

    @app.websocket("/ws")
    async def websocket_telemetry(ws: WebSocket) -> None:
        await ws.accept()
        clients.add(ws)
        try:
            await ws.send_json({
                "type": "telemetry",
                "reading": sensor.get_latest_reading(),
                "prediction": engine.get_latest_prediction(),
                "status": _build_status(sensor, engine),
                "history_updated": False,
            })
            while True:
                await ws.receive_text()
        except (WebSocketDisconnect, Exception):
            clients.discard(ws)

    return app


async def _telemetry_loop(
    sensor: SensorManager,
    engine: PredictionEngine,
    clients: set[WebSocket],
    db_path: Path | str,
) -> None:
    """Background 50 Hz loop: read sensor -> run ML -> save SQLite -> push WebSocket."""
    interval = 1.0 / SAMPLING_RATE
    tick = 0
    last_logged_ts = 0.0
    last_logged_activity = ""

    while True:
        start = time.monotonic()
        reading = await asyncio.to_thread(sensor.read_next_sample)
        prediction = None
        did_log = False

        if reading is not None:
            sample = [reading[k] for k in ("ax", "ay", "az", "gx", "gy", "gz")]
            prediction = await asyncio.to_thread(
                engine.add_sample, sample, mode=reading["mode"], now_ts=start
            )

        if prediction is not None:
            if (
                prediction["is_new_alert"]
                or prediction["activity"] != last_logged_activity
                or (start - last_logged_ts) >= 2.0
            ):
                await asyncio.to_thread(
                    log_prediction,
                    timestamp=prediction["timestamp"],
                    activity=prediction["activity"],
                    confidence=prediction["confidence"],
                    fall_detected=prediction["fall_detected"],
                    fall_probability=prediction["fall_probability"],
                    is_alert_event=prediction["is_new_alert"],
                    mode=prediction["mode"],
                    db_path=db_path,
                )
                last_logged_ts = start
                last_logged_activity = prediction["activity"]
                did_log = True

        tick += 1
        if prediction is not None or (tick % 5 == 0):
            payload = {
                "type": "telemetry",
                "reading": sensor.get_latest_reading(),
                "prediction": engine.get_latest_prediction(),
                "status": _build_status(sensor, engine),
                "history_updated": did_log,
            }
            for ws in list(clients):
                try:
                    await ws.send_json(payload)
                except Exception:
                    clients.discard(ws)

        await asyncio.sleep(max(0.002, interval - (time.monotonic() - start)))


app = create_app()
