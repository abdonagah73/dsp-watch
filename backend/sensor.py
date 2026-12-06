"""Reads live 6-axis motion frames from ESP32 over USB Serial."""

from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timezone
from typing import Any

import serial
import serial.tools.list_ports

DEFAULT_BAUDRATE = 115200
MAX_SERIAL_LINES_PER_READ = 20


def parse_serial_line(line: str) -> tuple[str, list[float] | str | None]:
    """Parse one CSV line from ESP32 into ('sample', vals), ('error', msg), or ('ignore', None)."""
    text = line.strip()
    if not text or text.startswith("INFO,") or text.startswith("ax,"):
        return ("ignore", None)
    if text.startswith("ERR,"):
        return ("error", text)

    parts = text.split(",")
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
    """Manages USB Serial connection and live readings from ESP32 + MPU6050."""

    def __init__(self, baudrate: int = DEFAULT_BAUDRATE) -> None:
        self.baudrate = baudrate
        self._lock = threading.Lock()

        self.port: str | None = None
        self.hardware_connected: bool = False
        self.last_error: str | None = None
        self.samples_received: int = 0

        self._serial: serial.Serial | None = None
        self._next_reconnect_ts: float = 0.0

        self.latest_reading: dict[str, Any] = self._empty_reading()

    @staticmethod
    def _empty_reading() -> dict[str, Any]:
        return {
            "timestamp": None,
            "ax": 0.0,
            "ay": 0.0,
            "az": 0.0,
            "gx": 0.0,
            "gy": 0.0,
            "gz": 0.0,
            "acc_mag": 0.0,
            "gyro_mag": 0.0,
            "samples_received": 0,
            "connected": False,
        }

    @staticmethod
    def list_serial_ports() -> list[dict[str, str]]:
        """Return available USB Serial COM ports."""
        return [
            {
                "device": str(p.device),
                "description": str(p.description or ""),
                "hwid": str(p.hwid or ""),
            }
            for p in serial.tools.list_ports.comports()
        ]

    def connect(self, port: str | None = None) -> dict[str, Any]:
        """Connect to ESP32 over USB Serial."""
        with self._lock:
            chosen = (port or self.port or "").strip()
            if not chosen:
                ports = self.list_serial_ports()
                if not ports:
                    raise ValueError(
                        "No serial port specified and no ESP32 USB serial device detected."
                    )
                chosen = ports[0]["device"]

            self.port = chosen
            self.last_error = None
            self.samples_received = 0
            self.latest_reading = self._empty_reading()
            self._open_serial(chosen)
        return self.get_status()

    def disconnect(self) -> dict[str, Any]:
        """Disconnect from ESP32 USB Serial."""
        with self._lock:
            self._close_serial()
            self.port = None
            self.last_error = None
            self.latest_reading = self._empty_reading()
        return self.get_status()

    def _open_serial(self, port: str) -> bool:
        self._close_serial()
        try:
            self._serial = serial.Serial(port, baudrate=self.baudrate, timeout=0.25)
            self.hardware_connected = True
            self.last_error = None
            return True
        except (serial.SerialException, OSError) as exc:
            self._serial = None
            self.hardware_connected = False
            self.last_error = f"Serial connection error on {port}: {exc}"
            self._next_reconnect_ts = time.monotonic() + 2.0
            return False

    def _close_serial(self) -> None:
        if self._serial is not None:
            try:
                self._serial.close()
            except (serial.SerialException, OSError):
                pass
            self._serial = None
        self.hardware_connected = False

    def close(self) -> None:
        with self._lock:
            self._close_serial()

    def _read_live_sample(self) -> list[float] | None:
        if self._serial is None or not self._serial.is_open:
            if self.port and time.monotonic() >= self._next_reconnect_ts:
                self._open_serial(self.port)
            return None

        try:
            for _ in range(MAX_SERIAL_LINES_PER_READ):
                raw_line = self._serial.readline()
                if not raw_line:
                    return None
                kind, payload = parse_serial_line(
                    raw_line.decode("utf-8", errors="replace")
                )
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
            self._close_serial()
            self._next_reconnect_ts = time.monotonic() + 2.0
            return None

    def read_next_sample(self) -> dict[str, Any] | None:
        """Read the next 6-axis frame from ESP32 if connected."""
        with self._lock:
            if not self.port and self._serial is None:
                return None

            vals = self._read_live_sample()
            if vals is None:
                return None

            self.samples_received += 1
            reading = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "ax": round(vals[0], 4),
                "ay": round(vals[1], 4),
                "az": round(vals[2], 4),
                "gx": round(vals[3], 4),
                "gy": round(vals[4], 4),
                "gz": round(vals[5], 4),
                "acc_mag": round(math.sqrt(vals[0] ** 2 + vals[1] ** 2 + vals[2] ** 2), 4),
                "gyro_mag": round(math.sqrt(vals[3] ** 2 + vals[4] ** 2 + vals[5] ** 2), 4),
                "samples_received": self.samples_received,
                "connected": True,
            }
            self.latest_reading = reading
            return dict(reading)

    def get_latest_reading(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.latest_reading)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "hardware_connected": self.hardware_connected,
                "port": self.port,
                "baudrate": self.baudrate,
                "samples_received": self.samples_received,
                "last_error": self.last_error,
            }
