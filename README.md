# Guardian — Human Activity & Fall Detection

An end-to-end **DSP + Machine Learning + IoT** wearable prototype that recognizes daily human activities and detects dangerous fall events in real time using an **ESP32**, an **MPU6050** 6-axis motion sensor, a **FastAPI + SQLite** backend, and a live single-page web dashboard.

![Guardian System Architecture](docs/images/system_architecture.png)

---

## 1. How It Works (End-to-End Pipeline)

1. **Motion Sensing (Hardware — 50 Hz):** The **MPU6050** captures 3-axis acceleration (`±8g`, in `g`) and 3-axis angular velocity (`±1000°/s`, in `rad/s`) with its onboard **21 Hz Digital Low-Pass Filter (DLPF)** enabled for anti-aliasing. The **ESP32** samples the sensor over I2C every `20 ms` (`50 Hz`) and streams CSV frames (`ax,ay,az,gx,gy,gz`) over USB Serial (`115200 baud`).
2. **Digital Signal Processing (`backend/preprocessing.py`):** Incoming samples are buffered into a **128-sample sliding window** (`2.56 s`, power of 2 for `rFFT`) with a **25-sample live stride** (`0.5 s` updates). Each `(128, 6)` window is transformed into **105 deterministic features**:
   - **48 Time-Domain Statistics:** mean, std, min, max, median, IQR, RMS, and energy across all 6 axes.
   - **16 Vector Magnitude Features:** stats + skewness & kurtosis on `acc_mag` and `gyro_mag` (orientation-invariant).
   - **8 Jerk Features:** discrete first derivative (`|diff(mag)| * 50 Hz`) capturing sudden impact spikes.
   - **2 Signal Magnitude Area (SMA) + 6 Pairwise Axis Correlations.**
   - **20 Frequency-Domain (`rFFT`) Features:** DC-removed dominant frequency, spectral energy, normalized Shannon spectral entropy, and spectral centroid across 5 signals.
   - **5 Biomechanical Fall Cues:** peak-to-trough range, free-fall ratio (`< 0.6g`), impact ratio (`> 2.2g`), post-impact stillness (`post_peak_std`), and posture tilt-angle change (`tilt_change_deg`).
3. **Dual ML Inference (`backend/prediction.py`):** Both offline training scripts and live inference call the exact same `extract_features()` function (zero training-serving skew):
   - **Activity Recognition (`models/activity_model.pkl`):** `SVM (RBF)` classifies 6 daily activities (*Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying*).
   - **Fall Detection (`models/fall_model.pkl`):** `XGBoost` detects falls with **10-second single-alert debouncing** and manual `Acknowledge Alert` support so one fall never spams duplicate alerts.
4. **Live Web Dashboard & Storage (`backend/` + `frontend/`):** Predictions are logged to **SQLite (WAL mode)** and streamed in real time over **WebSocket (`/ws`)** to the browser dashboard.

---

## 2. System Components & Hardware Wiring

| Component | Role | Key Specs |
| :--- | :--- | :--- |
| **ESP32 DevKitC (38-Pin)** | Microcontroller & USB bridge | `50 Hz` exact sampling loop, `115200 baud` USB Serial CSV |
| **MPU6050 (GY-521)** | 6-Axis Accelerometer + Gyroscope | I2C (`0x68`), `±8g`, `±1000°/s`, `21 Hz` DLPF anti-aliasing |
| **DSP & ML Pipeline** | Feature extraction & classification | `105` features (`rFFT` + Time + Biomechanical), `SVM (RBF)` + `XGBoost` |
| **FastAPI Backend** | Serial ingestion, inference & storage | REST APIs, `WS /ws`, `asyncio.to_thread`, SQLite WAL |
| **Web Dashboard** | Real-time clinical monitoring UI | Pure HTML5, CSS3, Vanilla JS (zero heavy frontend frameworks) |

### ESP32 ↔ MPU6050 Pin Connections

![ESP32 and MPU6050 Wiring Diagram](docs/images/hardware_wiring.png)

| MPU6050 Pin | ESP32 (38-Pin) Pin | Function |
| :---: | :---: | :--- |
| **VCC** | **3V3** (Top-Left `L1`) | 3.3V Power Supply |
| **GND** | **GND** (Top-Right `R1`) | Common Ground |
| **SCL** | **GPIO22** (`R3`) | I2C Clock Line (`400 kHz`) |
| **SDA** | **GPIO21** (`R6`) | I2C Data Line (`400 kHz`) |

---

## 3. Model Evaluation Results (Subject-Disjoint Splits)

All models were trained and evaluated with **strict subject-disjoint train/test splits** (`StandardScaler` fit strictly on training subjects) to eliminate data leakage.

### Activity Recognition — UCI HAR Raw 6-Axis @ 50 Hz (9 Held-Out Subjects, 2,947 Windows)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **SVM (RBF) — Saved Final** | **92.03%** | **92.18%** | **91.92%** | **92.00%** |
| XGBoost | 91.21% | 91.48% | 90.93% | 91.06% |
| Random Forest | 89.41% | 89.63% | 89.10% | 89.25% |
| KNN (k=7) | 86.63% | 87.54% | 86.18% | 86.36% |
| Decision Tree | 86.05% | 86.05% | 85.57% | 85.69% |

### Fall Detection — Raw SisFall @ 50 Hz (10 Held-Out Subjects, 5,421 Windows)

> **Metric Priority:** Missing a real fall (**False Negative**) is safety-critical, so model selection prioritizes **Fall Recall** alongside **Fall F1**.

| Model | Accuracy | Fall Precision | **Fall Recall** | Fall F1 | False Negatives (FN) | False Positives (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost — Saved Final** | **99.93%** | **100.00%** | **99.70%** | **99.85%** | **4** | **0** |
| Random Forest | 99.89% | 100.00% | 99.56% | 99.78% | 6 | 0 |
| KNN (k=7) | 99.87% | 99.93% | 99.56% | 99.74% | 6 | 1 |
| SVM (RBF) | 99.82% | 100.00% | 99.26% | 99.63% | 10 | 0 |
| Decision Tree | 99.24% | 98.02% | 98.96% | 98.49% | 14 | 27 |

### Confusion Matrices

| Activity Recognition (`SVM RBF`) | Fall Detection (`XGBoost`) |
| :---: | :---: |
| ![Activity Confusion Matrix](models/reports/activity_confusion_matrix.png) | ![Fall Confusion Matrix](models/reports/fall_confusion_matrix.png) |

---

## 4. Repository Structure

```text
Human-Activity-Fall-Detection/
├── hardware/
│   └── esp32_sensor/
│       └── esp32_sensor.ino            # ESP32 + MPU6050 firmware (50 Hz I2C -> USB Serial CSV)
├── backend/
│   ├── main.py                         # FastAPI server, REST APIs, and WebSocket /ws stream
│   ├── sensor.py                       # PySerial ESP32 reader, CSV parser & live counters
│   ├── preprocessing.py                # Shared 105-feature DSP & biomechanical extractor
│   ├── prediction.py                   # Sliding-window inference & 10s fall alert debouncing
│   └── database.py                     # SQLite (WAL mode) prediction history logger
├── frontend/
│   ├── index.html                      # Single-page live clinical telemetry dashboard
│   ├── style.css                       # Responsive calm UI styling
│   └── script.js                       # WebSocket client, live counters & hardware drawer
├── models/
│   ├── activity_model.pkl              # Saved SVM (RBF) activity classifier
│   ├── scaler.pkl                      # Activity StandardScaler
│   ├── preprocessing.pkl               # Feature names, class labels & sampling metadata
│   ├── fall_model.pkl                  # Saved XGBoost fall detector
│   ├── fall_scaler.pkl                 # Fall StandardScaler
│   ├── model_summary.json              # Final evaluation metrics summary
│   └── reports/                        # Classification reports, comparison JSONs & PNG matrices
├── training/
│   ├── download_datasets.py            # Automated downloader for UCI HAR & SisFall datasets
│   ├── 1_activity_recognition/         # train_activity.py, train_activity.ipynb & results/
│   └── 2_fall_detection/               # train_fall.py, train_fall.ipynb & results/
├── notebooks/                          # Original 4 Kaggle reference notebooks
├── docs/
│   ├── images/                         # Architecture & hardware wiring diagrams
│   ├── PRESENTATION_GUIDE_AR.md        # Arabic presentation & defense guide
│   └── CODE_WALKTHROUGH_AR.md          # Arabic file-by-file code walkthrough
├── tests/
│   └── test_pipeline.py                # Unit & FastAPI/WebSocket integration test suite
└── requirements.txt                    # Python dependencies
```

---

## 5. Quick Start

### 1. Install Python Dependencies (Python 3.10+)
```bash
pip install -r requirements.txt
```

### 2. Flash ESP32 Firmware
1. Wire the MPU6050 to the ESP32 using the 4-wire I2C diagram above.
2. Open [`hardware/esp32_sensor/esp32_sensor.ino`](hardware/esp32_sensor/esp32_sensor.ino) in **Arduino IDE**, select **`ESP32 Dev Module`** and your COM port, and click **Upload**.
3. Close the Arduino Serial Monitor so the COM port is free for the Python backend.

### 3. Start the Backend & Open the Dashboard
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000**, open **Hardware & Models**, select your ESP32 COM port, and click **Connect ESP32**.

### 4. (Optional) Re-download Datasets, Re-train Models, or Run Tests
```bash
# Re-download raw UCI HAR & SisFall datasets locally (gitignored)
python training/download_datasets.py

# Re-train models from scratch
python training/1_activity_recognition/train_activity.py
python training/2_fall_detection/train_fall.py

# Run unit & API integration tests
python -m pytest -v tests/test_pipeline.py
```

---

## 6. API Reference

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Live Guardian web dashboard |
| `GET /api/status` | ESP32 connection state, sample count, buffer fill & loaded models |
| `GET /api/current-reading` | Latest 6-axis reading (`ax..gz`, `acc_mag`, `gyro_mag`) |
| `GET /api/prediction` | Current activity, confidence, fall probability & debounced status |
| `GET /api/history?limit=50` | Recent prediction events stored in SQLite |
| `GET /api/ports` | Available USB Serial COM ports |
| `GET /api/models` | Final saved model metrics (`models/model_summary.json`) |
| `POST /api/connect` | Connect to ESP32 COM port (`{"port": "COM4"}`) |
| `POST /api/disconnect` | Disconnect active ESP32 serial port |
| `POST /api/fall/acknowledge` | Clear active fall alert banner and start 10s cooldown |
| `WS /ws` | Real-time WebSocket telemetry stream |

> **Safety Note:** Always test fall detection safely by gently dropping the secured sensor onto a soft cushion or pillow — never ask anyone to intentionally fall.
