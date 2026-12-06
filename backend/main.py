"""FastAPI backend server for Guardian AI Fall Detection & Activity Monitoring."""

from __future__ import annotations

import asyncio
import contextlib
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.database import (
    DEFAULT_DB_PATH,
    get_recent_history,
    init_db,
    log_prediction,
)
from backend.prediction import PredictionEngine
from backend.preprocessing import SAMPLING_RATE
from backend.sensor import SensorManager

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"


class ModeRequest(BaseModel):
    mode: str
    port: str | None = None


class DemoScenarioRequest(BaseModel):
    scenario: str


class ConnectionManager:
    """Tracks active WebSocket clients for live telemetry broadcast."""

    def __init__(self) -> None:
        self.active: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.active.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.active.discard(ws)

    async def broadcast(self, payload: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for ws in list(self.active):
            try:
                await ws.send_json(payload)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


def create_app(
    *,
    db_path: Path | str = DEFAULT_DB_PATH,
    start_worker: bool = True,
) -> FastAPI:
    """Create and configure the Guardian FastAPI application."""
    sensor_manager = SensorManager()
    prediction_engine = PredictionEngine()
    ws_manager = ConnectionManager()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        init_db(db_path)
        task: asyncio.Task | None = None
        if start_worker:
            task = asyncio.create_task(
                _telemetry_loop(sensor_manager, prediction_engine, ws_manager, db_path)
            )
        try:
            yield
        finally:
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            sensor_manager.close()

    app = FastAPI(
        title="Guardian — AI Fall Detection & Activity Monitoring",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.sensor_manager = sensor_manager
    app.state.prediction_engine = prediction_engine
    app.state.db_path = db_path

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if FRONTEND_DIR.exists():
        app.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="static",
        )

    @app.get("/", include_in_schema=False)
    def serve_index() -> FileResponse:
        index_path = FRONTEND_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_path))

    @app.get("/api/status")
    def api_status() -> dict[str, Any]:
        return {
            "backend_connected": True,
            **sensor_manager.get_status(),
            **prediction_engine.get_model_status(),
        }

    @app.get("/api/current-reading")
    def api_current_reading() -> dict[str, Any]:
        return sensor_manager.get_latest_reading()

    @app.get("/api/prediction")
    def api_prediction() -> dict[str, Any]:
        return prediction_engine.get_latest_prediction()

    @app.get("/api/history")
    def api_history(limit: int = Query(default=50, ge=1, le=500)) -> dict[str, Any]:
        rows = get_recent_history(limit=limit, db_path=db_path)
        return {"items": rows, "count": len(rows)}

    @app.get("/api/ports")
    def api_ports() -> dict[str, Any]:
        return {"ports": sensor_manager.list_serial_ports()}

    @app.post("/api/mode")
    def api_set_mode(body: ModeRequest) -> dict[str, Any]:
        try:
            status = sensor_manager.set_mode(body.mode, body.port)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        prediction_engine.reset_buffer()
        return {
            "backend_connected": True,
            **status,
            **prediction_engine.get_model_status(),
        }

    @app.post("/api/demo/scenario")
    def api_demo_scenario(body: DemoScenarioRequest) -> dict[str, Any]:
        try:
            res = sensor_manager.set_demo_scenario(body.scenario)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        prediction_engine.reset_buffer()
        return res

    @app.post("/api/fall/acknowledge")
    def api_acknowledge_fall() -> dict[str, Any]:
        return prediction_engine.acknowledge_fall()

    @app.websocket("/ws")
    async def websocket_telemetry(ws: WebSocket) -> None:
        await ws_manager.connect(ws)
        try:
            await ws.send_json({
                "type": "telemetry",
                "reading": sensor_manager.get_latest_reading(),
                "prediction": prediction_engine.get_latest_prediction(),
                "status": {
                    "backend_connected": True,
                    **sensor_manager.get_status(),
                    **prediction_engine.get_model_status(),
                },
            })
            while True:
                await ws.receive_text()
        except WebSocketDisconnect:
            ws_manager.disconnect(ws)
        except Exception:
            ws_manager.disconnect(ws)

    return app


async def _telemetry_loop(
    sensor_manager: SensorManager,
    prediction_engine: PredictionEngine,
    ws_manager: ConnectionManager,
    db_path: Path | str,
) -> None:
    """50 Hz background ingestion + inference + ~10 Hz WebSocket broadcast."""
    interval = 1.0 / SAMPLING_RATE
    tick = 0
    last_logged_ts = 0.0
    last_logged_activity = ""

    while True:
        loop_start = time.monotonic()
        reading = sensor_manager.read_next_sample()
        prediction = None

        if reading is not None:
            sample = [
                reading["ax"],
                reading["ay"],
                reading["az"],
                reading["gx"],
                reading["gy"],
                reading["gz"],
            ]
            prediction = prediction_engine.add_sample(
                sample, mode=reading["mode"], now_ts=loop_start
            )

        if prediction is not None:
            should_log = (
                prediction["is_new_alert"]
                or prediction["activity"] != last_logged_activity
                or (loop_start - last_logged_ts) >= 2.0
            )
            if should_log:
                log_prediction(
                    timestamp=prediction["timestamp"],
                    activity=prediction["activity"],
                    confidence=prediction["confidence"],
                    fall_detected=prediction["fall_detected"],
                    fall_probability=prediction["fall_probability"],
                    is_alert_event=prediction["is_new_alert"],
                    mode=prediction["mode"],
                    db_path=db_path,
                )
                last_logged_ts = loop_start
                last_logged_activity = prediction["activity"]

        tick += 1
        if prediction is not None or (tick % 5 == 0):
            await ws_manager.broadcast({
                "type": "telemetry",
                "reading": sensor_manager.get_latest_reading(),
                "prediction": prediction_engine.get_latest_prediction(),
                "status": {
                    "backend_connected": True,
                    **sensor_manager.get_status(),
                    **prediction_engine.get_model_status(),
                },
                "history_updated": prediction is not None,
            })

        elapsed = time.monotonic() - loop_start
        await asyncio.sleep(max(0.002, interval - elapsed))


app = create_app()
