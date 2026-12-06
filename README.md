# Guardian — AI Fall Detection & Human Activity Recognition System

**Guardian** is an end-to-end wearable AI prototype connecting an **ESP32 + MPU6050**, step-by-step **UCI HAR & SisFall** training folders, a **FastAPI + SQLite** backend, and a clean live dashboard showing real-time ESP32 sensor counters, recognized activities, and fall alerts.

---

## 1. Project Structure (Organized from Training to Live Dashboard)

- **Arabic Presentation & Defense Guide:** [docs/PRESENTATION_GUIDE_AR.md](docs/PRESENTATION_GUIDE_AR.md)
- **Arabic Code Walkthrough (File by File):** [docs/CODE_WALKTHROUGH_AR.md](docs/CODE_WALKTHROUGH_AR.md)

```text
dsp watch/
├── training/
│   ├── download_datasets.py
│   ├── 1_activity_recognition/
│   │   ├── dataset/                 # Full UCI HAR Dataset (local, gitignored)
│   │   ├── train_activity.py        # Step-by-step training script
│   │   ├── train_activity.ipynb     # Notebook for TA walkthrough
│   │   └── results/                 # Accuracy reports & confusion matrix
│   └── 2_fall_detection/
│       ├── dataset/                 # Full Raw SisFall Dataset (local, gitignored)
│       ├── train_fall.py            # Step-by-step training script
│       ├── train_fall.ipynb         # Notebook for TA walkthrough
│       └── results/                 # Fall Recall reports & confusion matrix
├── models/
│   ├── activity_model.pkl           # Final Activity model (SVM RBF — 92.03% Acc)
│   ├── scaler.pkl                   # Activity feature StandardScaler
│   ├── preprocessing.pkl            # Feature & label metadata
│   ├── fall_model.pkl               # Final Fall model (XGBoost — 99.70% Fall Recall)
│   ├── fall_scaler.pkl              # Fall feature StandardScaler
│   ├── model_summary.json           # Final saved model summary & metrics
│   └── reports/                     # Saved evaluation JSON, TXT, PNG files
├── hardware/
│   └── esp32_sensor.ino             # 50 Hz I2C MPU6050 -> USB Serial CSV
├── backend/
│   ├── preprocessing.py             # Shared 105-feature extractor (training = live)
│   ├── database.py                  # SQLite history (WAL mode)
│   ├── sensor.py                    # LIVE ESP32 USB Serial reader + counters
│   ├── prediction.py                # Sliding-window ML inference + 10s debouncing
│   └── main.py                      # FastAPI REST + WebSocket server
├── frontend/
│   ├── index.html                   # Centered Guardian header + live ESP32 counters
│   ├── style.css                    # Calm minimal styling
│   └── script.js                    # Live WebSocket & ESP32 connection controls
├── notebooks/                       # Original 4 Kaggle reference notebooks
├── docs/                            # Arabic study & defense guides
└── tests/
    └── test_pipeline.py             # Unit & integration test suite
```

---

## 2. Model Evaluation Results (Subject-Disjoint Test Sets)

### Activity Recognition — UCI HAR Raw 6-Axis @ 50 Hz (9 Held-Out Test Subjects, 2,947 Windows)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :---: | :---: | :---: | :---: |
| **SVM (RBF) — Saved Final** | **0.9203** | **0.9218** | **0.9192** | **0.9200** |
| XGBoost | 0.9121 | 0.9148 | 0.9093 | 0.9106 |
| Random Forest | 0.8941 | 0.8963 | 0.8910 | 0.8925 |
| KNN (k=7) | 0.8663 | 0.8754 | 0.8618 | 0.8636 |
| Decision Tree | 0.8605 | 0.8605 | 0.8557 | 0.8569 |

### Fall Detection — Raw SisFall @ 50 Hz (10 Held-Out Test Subjects, 5,421 Windows)

| Model | Accuracy | Fall Precision | **Fall Recall** | Fall F1 | False Negatives (FN) | False Positives (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost — Saved Final** | **0.9993** | **1.0000** | **0.9970** | **0.9985** | **4** | **0** |
| Random Forest | 0.9989 | 1.0000 | 0.9956 | 0.9978 | 6 | 0 |
| KNN (k=7) | 0.9987 | 0.9993 | 0.9956 | 0.9974 | 6 | 1 |
| SVM (RBF) | 0.9982 | 1.0000 | 0.9926 | 0.9963 | 10 | 0 |
| Decision Tree | 0.9924 | 0.9802 | 0.9896 | 0.9849 | 14 | 27 |

---

## 3. Running the Project

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. (Optional) Re-download Datasets or Re-train from Scratch
```bash
python training/download_datasets.py
python training/1_activity_recognition/train_activity.py
python training/2_fall_detection/train_fall.py
```

### 3. Upload ESP32 Firmware & Connect Hardware
1. Wire MPU6050 to ESP32: `3.3V -> VCC`, `GND -> GND`, `GPIO22 -> SCL`, `GPIO21 -> SDA`.
2. Upload [hardware/esp32_sensor.ino](hardware/esp32_sensor.ino) from Arduino IDE, then close Serial Monitor.

### 4. Start the Server & Open the Dashboard
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000**, select your ESP32 COM port in **ESP32 & Saved Models**, and click **Connect ESP32**.

---

## 4. API Endpoints (LIVE Hardware Only)

- `GET /` — Minimal Guardian dashboard (centered title + live ESP32 counters)
- `GET /api/status` — ESP32 connection status, `samples_received`, `buffer_fill`, and loaded model status
- `GET /api/current-reading` — Latest 6-axis ESP32 readings (`ax, ay, az, gx, gy, gz`, `acc_mag`, `gyro_mag`)
- `GET /api/prediction` — Latest activity, confidence, and debounced fall status
- `GET /api/history?limit=50` — Recent predictions stored in SQLite
- `GET /api/ports` — Detected USB serial ports
- `GET /api/models` — Summary of final saved models (`models/model_summary.json`)
- `POST /api/connect` — Connect to ESP32 COM port (`{"port": "COM3"}`)
- `POST /api/disconnect` — Disconnect ESP32 COM port
- `POST /api/fall/acknowledge` — Clear active fall alert banner
- `WS /ws` — Real-time WebSocket stream

CORS defaults to `http://127.0.0.1:8000` and `http://localhost:8000` (override with `GUARDIAN_CORS_ORIGINS`).
