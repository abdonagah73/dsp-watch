"""Centralized paths, constants, and environment configuration for Guardian."""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR: Path = Path(__file__).resolve().parent.parent
MODELS_DIR: Path = ROOT_DIR / "models"
REPORTS_DIR: Path = MODELS_DIR / "reports"
FRONTEND_DIR: Path = ROOT_DIR / "frontend"
DEFAULT_DB_PATH: Path = Path(__file__).resolve().parent / "guardian.db"

SAMPLING_RATE: int = 50
WINDOW_SIZE: int = 128
LIVE_PREDICT_STRIDE: int = 25
FALL_COOLDOWN_SECONDS: float = 10.0

DEFAULT_BAUDRATE: int = 115200
SERIAL_TIMEOUT_SECONDS: float = 0.25
MAX_SERIAL_LINES_PER_READ: int = 20

_raw_origins = os.environ.get("GUARDIAN_CORS_ORIGINS", "").strip()
CORS_ORIGINS: list[str] = (
    [o.strip() for o in _raw_origins.split(",") if o.strip()]
    if _raw_origins
    else ["http://127.0.0.1:8000", "http://localhost:8000"]
)
