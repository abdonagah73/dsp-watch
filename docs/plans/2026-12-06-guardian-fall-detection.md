# Guardian — AI Fall Detection & Human Activity Recognition Implementation Plan

**Goal:** Build an end-to-end prototype connecting ESP32 + MPU6050 (50 Hz USB Serial), FastAPI + SQLite backend, unified ML pipelines (UCI HAR activity recognition + SisFall fall detection), and a calm single-page web dashboard.

**Architecture:** ESP32 streams 6-axis motion readings (`ax,ay,az` in `g`, `gx,gy,gz` in `rad/s`) at 50 Hz over USB Serial. `backend/sensor.py` (or a physics-based `DEMO MODE` generator) populates a 128-sample (2.56s) rolling window. Both offline training and live inference import `backend/preprocessing.py` to extract 105 deterministic time/frequency/biomechanical features for `activity_model.pkl` and `fall_model.pkl`, with 10s fall alert debouncing, SQLite history logging, and WebSocket + REST streaming to the dashboard.

**Tech Stack:** Python 3.12, NumPy, Pandas, SciPy, Scikit-learn, XGBoost, Joblib, Matplotlib, Seaborn, FastAPI, Uvicorn, PySerial, Pydantic, SQLite, Arduino C++ (`Wire.h`), HTML5/CSS3/Vanilla JS + Chart.js, Pytest.

**Target Branch:** `V1-initial-setup` -> merged into `main` on `https://github.com/abdonagah73/dsp-watch` (Public).

## Global Constraints
- Preserve all four original `.ipynb` notebooks untouched.
- Zero data leakage: strict subject-disjoint splits on both UCI HAR and SisFall; fit scalers on training split only.
- 100% training/inference parity via shared `backend/preprocessing.py`.
- Transparent `DEMO` vs `LIVE` labeling (`simulated: true` in DEMO mode).
- Exact palette (`#F7F8FA`, `#FFFFFF`, `#527A78`, `#263238`, `#84909A`, `#5A9B78`, `#D9A441`, `#D96B6B`) and `Inter` font.
- Safe testing only (never ask anyone to fall).
