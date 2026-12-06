"""Reads 6-axis motion readings from ESP32 USB Serial (LIVE) or simulated waveforms (DEMO)."""

from __future__ import annotations

import math
import threading
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import serial
import serial.tools.list_ports

from backend.preprocessing import SAMPLING_RATE

DEFAULT_BAUDRATE = 115200
MAX_SERIAL_LINES_PER_READ = 20
VALID_DEMO_SCENARIOS = {
    "auto",
    "walking",
    "sitting",
    "standing",
    "laying",
    "walking_upstairs",
    "fall",
}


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
    """Manages LIVE USB serial hardware input and clearly labeled DEMO simulation."""

    def __init__(self, baudrate: int = DEFAULT_BAUDRATE) -> None:
        self.baudrate = baudrate
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(42)

        self.mode: str = "DEMO"
        self.port: str | None = None
        self.hardware_connected: bool = False
        self.last_error: str | None = None

        self.demo_scenario: str = "auto"
        self._demo_start_ts: float = time.monotonic()
        self._demo_step: int = 0

        self._serial: serial.Serial | None = None
        self._next_reconnect_ts: float = 0.0

        self.latest_reading: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ax": 0.0, "ay": 0.0, "az": 0.0,
            "gx": 0.0, "gy": 0.0, "gz": 0.0,
            "acc_mag": 0.0, "gyro_mag": 0.0,
            "mode": "DEMO",
            "simulated": True,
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

    def set_mode(self, mode: str, port: str | None = None) -> dict[str, Any]:
        """Switch between DEMO (simulated) and LIVE (ESP32 USB) modes."""
        normalized = mode.strip().upper()
        if normalized not in {"DEMO", "LIVE"}:
            raise ValueError("Mode must be 'DEMO' or 'LIVE'.")

        with self._lock:
            if normalized == "DEMO":
                self._close_serial()
                self.mode = "DEMO"
                self.last_error = None
                self._demo_start_ts = time.monotonic()
            else:
                chosen = (port or self.port or "").strip()
                if not chosen:
                    ports = self.list_serial_ports()
                    if not ports:
                        raise ValueError("No serial port specified and no USB serial devices detected.")
                    chosen = ports[0]["device"]
                self.port = chosen
                self.mode = "LIVE"
                self.last_error = None
                self._open_serial(chosen)
        return self.get_status()

    def set_demo_scenario(self, scenario: str) -> dict[str, Any]:
        """Choose which simulated activity to generate in DEMO mode."""
        sc = scenario.strip().lower()
        if sc not in VALID_DEMO_SCENARIOS:
            raise ValueError(f"Unknown demo scenario '{scenario}'.")
        with self._lock:
            self.demo_scenario = sc
            self._demo_start_ts = time.monotonic()
            self._demo_step = 0
        return {"scenario": sc, "mode": self.mode, "simulated": self.mode == "DEMO"}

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

    def _generate_demo_sample(self) -> list[float]:
        """Generate one realistic 50 Hz 6-axis sample for the active DEMO scenario."""
        t = self._demo_step / float(SAMPLING_RATE)
        self._demo_step += 1

        sc = self.demo_scenario
        if sc == "auto":
            cycle = (time.monotonic() - self._demo_start_ts) % 32.0
            if cycle < 8.0:
                sc = "walking"
            elif cycle < 14.0:
                sc = "standing"
            elif cycle < 20.0:
                sc = "sitting"
            elif cycle < 26.0:
                sc = "walking_upstairs"
            else:
                sc = "laying"

        n_acc = self._rng.normal(0.0, 0.015, 3)
        n_gyro = self._rng.normal(0.0, 0.02, 3)

        if sc == "walking":
            w = 2.0 * math.pi * 1.9 * t
            ax, ay, az = 0.99 + 0.24 * math.sin(w) + 0.08 * math.cos(2 * w), -0.18 + 0.14 * math.sin(w + 0.6), -0.07 + 0.16 * math.cos(w)
            gx, gy, gz = 0.45 * math.sin(w), 0.35 * math.cos(w + 0.4), 0.25 * math.sin(w + 1.1)
        elif sc == "walking_upstairs":
            w = 2.0 * math.pi * 1.7 * t
            ax, ay, az = 0.95 + 0.30 * math.sin(w) + 0.10 * math.sin(2 * w), -0.27 + 0.18 * math.cos(w), -0.16 + 0.20 * math.sin(w + 0.8)
            gx, gy, gz = 0.55 * math.sin(w + 0.3), 0.48 * math.cos(w), 0.30 * math.sin(2 * w)
        elif sc == "sitting":
            ax, ay, az = 0.95 + 0.015 * math.sin(2 * math.pi * 0.25 * t), 0.14 + 0.01 * math.cos(2 * math.pi * 0.2 * t), 0.15
            gx, gy, gz = 0.01, -0.01, 0.005
        elif sc == "standing":
            ax, ay, az = 1.00, -0.16, -0.03
            gx, gy, gz = 0.005, 0.005, -0.005
        elif sc == "laying":
            ax, ay, az = 0.07, 0.65, 0.74
            gx, gy, gz = 0.005, 0.0, 0.005
        elif sc == "fall":
            # 3-phase fall: walk -> brief free-fall dip -> impact spike -> laying motionless
            if t < 0.60:
                w = 2.0 * math.pi * 1.8 * t
                ax, ay, az = 0.99 + 0.22 * math.sin(w), -0.18 + 0.12 * math.cos(w), -0.07 + 0.12 * math.sin(w)
                gx, gy, gz = 0.35 * math.sin(w), 0.3 * math.cos(w), 0.2
            elif t < 0.88:
                ax, ay, az = 0.18, 0.12, 0.10
                gx, gy, gz = 2.4, -1.9, 1.4
            elif t < 1.16:
                pulse = math.sin(math.pi * (t - 0.88) / 0.28)
                ax, ay, az = 0.4 + 2.9 * pulse, 0.5 + 2.4 * pulse, 0.3 + 2.2 * pulse
                gx, gy, gz = 5.5 * pulse, -4.8 * pulse, 3.2 * pulse
            else:
                ax, ay, az = 0.07, 0.65, 0.74
                gx, gy, gz = 0.01, -0.01, 0.0
        else:
            ax, ay, az, gx, gy, gz = 1.0, 0.0, 0.0, 0.0, 0.0, 0.0

        return [
            float(ax + n_acc[0]), float(ay + n_acc[1]), float(az + n_acc[2]),
            float(gx + n_gyro[0]), float(gy + n_gyro[1]), float(gz + n_gyro[2]),
        ]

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
                kind, payload = parse_serial_line(raw_line.decode("utf-8", errors="replace"))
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
        """Read the next 6-axis frame from LIVE hardware or DEMO simulator."""
        with self._lock:
            mode = self.mode
            vals = self._generate_demo_sample() if mode == "DEMO" else self._read_live_sample()
            if vals is None:
                return None

            reading = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "ax": round(vals[0], 4), "ay": round(vals[1], 4), "az": round(vals[2], 4),
                "gx": round(vals[3], 4), "gy": round(vals[4], 4), "gz": round(vals[5], 4),
                "acc_mag": round(math.sqrt(vals[0] ** 2 + vals[1] ** 2 + vals[2] ** 2), 4),
                "gyro_mag": round(math.sqrt(vals[3] ** 2 + vals[4] ** 2 + vals[5] ** 2), 4),
                "mode": mode,
                "simulated": mode == "DEMO",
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
                "demo_scenario": self.demo_scenario,
                "hardware_connected": self.hardware_connected,
                "port": self.port,
                "baudrate": self.baudrate,
                "last_error": self.last_error,
            }
