"""Simulated 50 Hz 6-axis motion waveform generator for DEMO MODE."""

from __future__ import annotations

import math
import time

import numpy as np

from backend.config import SAMPLING_RATE

VALID_DEMO_SCENARIOS: set[str] = {
    "auto",
    "walking",
    "sitting",
    "standing",
    "laying",
    "walking_upstairs",
    "fall",
}


class DemoWaveformGenerator:
    """Generates clearly labeled simulated 6-axis [ax, ay, az, gx, gy, gz] waveforms."""

    def __init__(self, seed: int = 42) -> None:
        self._rng = np.random.default_rng(seed)
        self.scenario: str = "auto"
        self._start_ts: float = time.monotonic()
        self._step: int = 0

    def set_scenario(self, scenario: str) -> str:
        sc = scenario.strip().lower()
        if sc not in VALID_DEMO_SCENARIOS:
            raise ValueError(
                f"Unknown demo scenario '{scenario}'. Must be one of {sorted(VALID_DEMO_SCENARIOS)}."
            )
        self.scenario = sc
        self._start_ts = time.monotonic()
        self._step = 0
        return sc

    def reset_clock(self) -> None:
        self._start_ts = time.monotonic()

    @staticmethod
    def _active_auto_scenario(elapsed: float) -> str:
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

    def next_sample(self) -> list[float]:
        """Return the next simulated [ax, ay, az, gx, gy, gz] frame at 50 Hz."""
        t = self._step / float(SAMPLING_RATE)
        self._step += 1
        elapsed = time.monotonic() - self._start_ts

        sc = (
            self._active_auto_scenario(elapsed)
            if self.scenario == "auto"
            else self.scenario
        )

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
            ax, ay, az = 1.00, -0.16, -0.03
            gx, gy, gz = 0.005, 0.005, -0.005
        elif sc == "laying":
            ax, ay, az = 0.07, 0.65, 0.74
            gx, gy, gz = 0.005, 0.0, 0.005
        elif sc == "fall":
            # 3-phase physical fall: upright walk -> free-fall dip -> impact spike -> laying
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

        return [
            float(ax + noise_acc[0]),
            float(ay + noise_acc[1]),
            float(az + noise_acc[2]),
            float(gx + noise_gyro[0]),
            float(gy + noise_gyro[1]),
            float(gz + noise_gyro[2]),
        ]
