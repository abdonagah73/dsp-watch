"""Sensor input manager supporting LIVE ESP32 Serial USB and DEMO simulation."""

from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timezone
from typing import Any

import serial
import serial.tools.list_ports

from backend.config import (
    DEFAULT_BAUDRATE,
    MAX_SERIAL_LINES_PER_READ,
    SERIAL_TIMEOUT_SECONDS,
)
from backend.simulator import VALID_DEMO_SCENARIOS, DemoWaveformGenerator

__all__ = ["SensorManager", "VALID_DEMO_SCENARIOS", "parse_serial_line"]


def parse_serial_line(line: str) -> tuple[str, list[float] | str | None]:
    """Parse one CSV line from ESP32 into ('sample', vals), ('error', msg), or ('ignore', None)."""
    stripped = line.strip()
    if not stripped or stripped.startswith("INFO,") or stripped.startswith("ax,"):
        return ("ignore", None)
    if stripped.startswith("ERR,"):
        return ("error", stripped)

    parts = stripped.split(",")
    if len(parts) != 6:
        return ("ignore", None)

    try:
        vals = [float(p.strip()) for p in parts]
    except ValueError:
        return ("ignore", None)

    if not all(math.isfinite(v) for v in vals):
        return ("ignore", None)

    return ("sample", vals)


class SensorManager:
    """Manages reading 6-axis [ax, ay, az, gx, gy, gz] frames from ESP32 or DEMO simulator."""

    def __init__(self, baudrate: int = DEFAULT_BAUDRATE) -> None:
        self.baudrate = baudrate
        self._lock = threading.Lock()
        self._simulator = DemoWaveformGenerator(seed=42)

        self.mode: str = "DEMO"
        self.port: str | None = None
        self.hardware_connected: bool = False
        self.last_error: str | None = None

        self._serial: serial.Serial | None = None
        self._next_reconnect_ts: float = 0.0

        self.latest_reading: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ax": 0.0,
            "ay": 0.0,
            "az": 0.0,
            "gx": 0.0,
            "gy": 0.0,
            "gz": 0.0,
            "acc_mag": 0.0,
            "gyro_mag": 0.0,
            "mode": "DEMO",
            "simulated": True,
        }

    @property
    def demo_scenario(self) -> str:
        return self._simulator.scenario

    @staticmethod
    def list_serial_ports() -> list[dict[str, str]]:
        """Enumerate available USB Serial ports on the host."""
        return [
            {
                "device": str(p.device),
                "description": str(p.description or ""),
                "hwid": str(p.hwid or ""),
            }
            for p in serial.tools.list_ports.comports()
        ]

    def set_mode(self, mode: str, port: str | None = None) -> dict[str, Any]:
        """Switch between DEMO and LIVE hardware modes."""
        normalized = mode.strip().upper()
        if normalized not in {"DEMO", "LIVE"}:
            raise ValueError("Mode must be 'DEMO' or 'LIVE'.")

        with self._lock:
            if normalized == "DEMO":
                self._close_serial_unlocked()
                self.mode = "DEMO"
                self.hardware_connected = False
                self.last_error = None
                self._simulator.reset_clock()
            else:
                chosen_port = (port or self.port or "").strip()
                if not chosen_port:
                    available = self.list_serial_ports()
                    if not available:
                        raise ValueError(
                            "No serial port specified and no USB serial devices detected."
                        )
                    chosen_port = available[0]["device"]

                self.port = chosen_port
                self.mode = "LIVE"
                self.last_error = None
                self._open_serial_unlocked(chosen_port)

        return self.get_status()

    def set_demo_scenario(self, scenario: str) -> dict[str, Any]:
        """Select a clearly labeled DEMO simulation scenario."""
        with self._lock:
            sc = self._simulator.set_scenario(scenario)
        return {"scenario": sc, "mode": self.mode, "simulated": self.mode == "DEMO"}

    def _open_serial_unlocked(self, port: str) -> bool:
        self._close_serial_unlocked()
        try:
            self._serial = serial.Serial(
                port, baudrate=self.baudrate, timeout=SERIAL_TIMEOUT_SECONDS
            )
            self.hardware_connected = True
            self.last_error = None
            return True
        except (serial.SerialException, OSError) as exc:
            self._serial = None
            self.hardware_connected = False
            self.last_error = f"Serial connection error on {port}: {exc}"
            self._next_reconnect_ts = time.monotonic() + 2.0
            return False

    def _close_serial_unlocked(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            except (serial.SerialException, OSError):
                pass
            self._serial = None
        self.hardware_connected = False

    def close(self) -> None:
        with self._lock:
            self._close_serial_unlocked()

    def _read_live_sample_unlocked(self) -> list[float] | None:
        if self._serial is None or not self._serial.is_open:
            now = time.monotonic()
            if self.port and now >= self._next_reconnect_ts:
                self._open_serial_unlocked(self.port)
            return None

        try:
            for _ in range(MAX_SERIAL_LINES_PER_READ):
                raw_line = self._serial.readline()
                if not raw_line:
                    return None
                line = raw_line.decode("utf-8", errors="replace")
                kind, payload = parse_serial_line(line)
                if kind == "ignore":
                    continue
                if kind == "error":
                    self.last_error = f"ESP32 sensor error: {payload}"
                    return None
                if kind == "sample" and isinstance(payload, list):
                    self.hardware_connected = True
                    self.last_error = None
                    return payload
            return None
        except (serial.SerialException, OSError) as exc:
            self.last_error = f"Serial read error: {exc}"
            self._close_serial_unlocked()
            self._next_reconnect_ts = time.monotonic() + 2.0
            return None

    def read_next_sample(self) -> dict[str, Any] | None:
        """Read next 6-axis reading from LIVE serial or DEMO generator."""
        with self._lock:
            current_mode = self.mode
            if current_mode == "DEMO":
                vals = self._simulator.next_sample()
            else:
                vals = self._read_live_sample_unlocked()
                if vals is None:
                    return None

            acc_mag = float(math.sqrt(vals[0] ** 2 + vals[1] ** 2 + vals[2] ** 2))
            gyro_mag = float(math.sqrt(vals[3] ** 2 + vals[4] ** 2 + vals[5] ** 2))
            reading = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "ax": round(vals[0], 4),
                "ay": round(vals[1], 4),
                "az": round(vals[2], 4),
                "gx": round(vals[3], 4),
                "gy": round(vals[4], 4),
                "gz": round(vals[5], 4),
                "acc_mag": round(acc_mag, 4),
                "gyro_mag": round(gyro_mag, 4),
                "mode": current_mode,
                "simulated": current_mode == "DEMO",
            }
            self.latest_reading = reading
            return dict(reading)

    def get_latest_reading(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.latest_reading)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "mode": self.mode,
                "simulated": self.mode == "DEMO",
                "demo_scenario": self._simulator.scenario,
                "hardware_connected": self.hardware_connected,
                "port": self.port,
                "baudrate": self.baudrate,
                "last_error": self.last_error,
            }
