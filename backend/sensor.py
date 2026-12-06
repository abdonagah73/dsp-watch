"""Sensor input manager supporting LIVE ESP32 Serial USB and DEMO simulation."""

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

VALID_DEMO_SCENARIOS = {
    "auto",
    "walking",
    "sitting",
    "standing",
    "laying",
    "walking_upstairs",
    "fall",
}


class SensorManager:
    """Manages reading 6-axis [ax, ay, az, gx, gy, gz] frames from ESP32 or DEMO simulator."""

    def __init__(self, baudrate: int = 115200) -> None:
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

    @staticmethod
    def list_serial_ports() -> list[dict[str, str]]:
        """Enumerate available USB Serial ports on the host."""
        ports = []
        for p in serial.tools.list_ports.comports():
            ports.append({
                "device": str(p.device),
                "description": str(p.description or ""),
                "hwid": str(p.hwid or ""),
            })
        return ports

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
                self._demo_start_ts = time.monotonic()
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
        sc = scenario.strip().lower()
        if sc not in VALID_DEMO_SCENARIOS:
            raise ValueError(
                f"Unknown demo scenario '{scenario}'. Must be one of {sorted(VALID_DEMO_SCENARIOS)}."
            )
        with self._lock:
            self.demo_scenario = sc
            self._demo_start_ts = time.monotonic()
            self._demo_step = 0
        return {"scenario": sc, "mode": self.mode, "simulated": self.mode == "DEMO"}

    def _open_serial_unlocked(self, port: str) -> bool:
        self._close_serial_unlocked()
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

    def _active_auto_scenario(self, elapsed: float) -> str:
        # Cycle smoothly: walking (8s) -> standing (6s) -> sitting (6s) -> walking_upstairs (6s) -> laying (6s)
        cycle = elapsed % 32.0
        if cycle < 8.0:
            return "walking"
        if cycle < 14.0:
            return "standing"
        if cycle < 20.0:
            return "sitting"
        if cycle < 26.0:
            return "walking_upstairs"
        return "laying"

    def _generate_demo_sample_unlocked(self) -> list[float]:
        t = self._demo_step / float(SAMPLING_RATE)
        self._demo_step += 1
        elapsed = time.monotonic() - self._demo_start_ts

        sc = self.demo_scenario
        if sc == "auto":
            sc = self._active_auto_scenario(elapsed)

        noise_acc = self._rng.normal(0.0, 0.015, 3)
        noise_gyro = self._rng.normal(0.0, 0.02, 3)

        if sc == "walking":
            w = 2.0 * math.pi * 1.9 * t
            ax = 0.99 + 0.24 * math.sin(w) + 0.08 * math.cos(2 * w)
            ay = -0.18 + 0.14 * math.sin(w + 0.6)
            az = -0.07 + 0.16 * math.cos(w)
            gx = 0.45 * math.sin(w)
            gy = 0.35 * math.cos(w + 0.4)
            gz = 0.25 * math.sin(w + 1.1)
        elif sc == "walking_upstairs":
            w = 2.0 * math.pi * 1.7 * t
            ax = 0.95 + 0.30 * math.sin(w) + 0.10 * math.sin(2 * w)
            ay = -0.27 + 0.18 * math.cos(w)
            az = -0.16 + 0.20 * math.sin(w + 0.8)
            gx = 0.55 * math.sin(w + 0.3)
            gy = 0.48 * math.cos(w)
            gz = 0.30 * math.sin(2 * w)
        elif sc == "sitting":
            ax = 0.95 + 0.015 * math.sin(2 * math.pi * 0.25 * t)
            ay = 0.14 + 0.01 * math.cos(2 * math.pi * 0.2 * t)
            az = 0.15
            gx, gy, gz = 0.01, -0.01, 0.005
        elif sc == "standing":
            ax = 1.00
            ay = -0.16
            az = -0.03
            gx, gy, gz = 0.005, 0.005, -0.005
        elif sc == "laying":
            ax = 0.07
            ay = 0.65
            az = 0.74
            gx, gy, gz = 0.005, 0.0, 0.005
        elif sc == "fall":
            # 3-phase physical fall sequence synced to SisFall/MPU6050 characteristics:
            # 0.00-0.60s: upright walking -> 0.60-0.88s: free-fall dip (~0.25g) ->
            # 0.88-1.16s: impact spike (~4.5g + 6.5 rad/s) -> >1.16s: laying motionless
            if t < 0.60:
                w = 2.0 * math.pi * 1.8 * t
                ax = 0.99 + 0.22 * math.sin(w)
                ay = -0.18 + 0.12 * math.cos(w)
                az = -0.07 + 0.12 * math.sin(w)
                gx, gy, gz = 0.35 * math.sin(w), 0.3 * math.cos(w), 0.2
            elif t < 0.88:
                ax, ay, az = 0.18, 0.12, 0.10
                gx, gy, gz = 2.4, -1.9, 1.4
            elif t < 1.16:
                phase = (t - 0.88) / 0.28
                pulse = math.sin(math.pi * phase)
                ax = 0.4 + 2.9 * pulse
                ay = 0.5 + 2.4 * pulse
                az = 0.3 + 2.2 * pulse
                gx = 5.5 * pulse
                gy = -4.8 * pulse
                gz = 3.2 * pulse
            else:
                ax, ay, az = 0.07, 0.65, 0.74
                gx, gy, gz = 0.01, -0.01, 0.0
        else:
            ax, ay, az = 1.0, 0.0, 0.0
            gx, gy, gz = 0.0, 0.0, 0.0

        sample = [
            float(ax + noise_acc[0]),
            float(ay + noise_acc[1]),
            float(az + noise_acc[2]),
            float(gx + noise_gyro[0]),
            float(gy + noise_gyro[1]),
            float(gz + noise_gyro[2]),
        ]
        return sample

    def _read_live_sample_unlocked(self) -> list[float] | None:
        if self._serial is None or not self._serial.is_open:
            now = time.monotonic()
            if self.port and now >= self._next_reconnect_ts:
                self._open_serial_unlocked(self.port)
            return None

        try:
            while self._serial.in_waiting > 0 or True:
                raw_line = self._serial.readline()
                if not raw_line:
                    return None
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                if line.startswith("INFO,") or line.startswith("ax,"):
                    continue
                if line.startswith("ERR,"):
                    self.last_error = f"ESP32 sensor error: {line}"
                    return None

                parts = line.split(",")
                if len(parts) != 6:
                    continue
                try:
                    vals = [float(p.strip()) for p in parts]
                except ValueError:
                    continue
                self.hardware_connected = True
                self.last_error = None
                return vals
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
                vals = self._generate_demo_sample_unlocked()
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
                "demo_scenario": self.demo_scenario,
                "hardware_connected": self.hardware_connected,
                "port": self.port,
                "baudrate": self.baudrate,
                "last_error": self.last_error,
            }
