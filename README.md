# Guardian — AI Fall Detection & Human Activity Recognition System

**Guardian** is an end-to-end wearable AI prototype that detects human daily activities (`Walking`, `Walking Upstairs`, `Walking Downstairs`, `Sitting`, `Standing`, `Laying`) and high-risk fall events using an **ESP32 + MPU6050**, a **FastAPI** backend with **SQLite** logging, two **50 Hz**-aligned machine learning models, and a calm single-page web dashboard.

---

## 1. System Architecture

```text
MPU6050 (6-axis @ 50 Hz: g, rad/s)
   │  I2C (SDA=GPIO21, SCL=GPIO22)
   ▼
ESP32 Microcontroller (hardware/esp32_sensor.ino)
   │  USB Serial CSV @ 115200 baud (or DEMO Simulator)
   ▼
FastAPI Backend (backend/sensor.py -> backend/main.py)
   │  Rolling 128-sample (2.56 s) window, 25-sample (0.50 s) stride
   ▼
Shared Preprocessing (backend/preprocessing.py)
   │  105 deterministic time, frequency (rFFT), & biomechanical features
   ├──► Activity Model (models/activity_model.pkl — SVM RBF)
   └──► Fall Model     (models/fall_model.pkl — XGBoost)
   │  10 s single-event fall alert debouncing (backend/prediction.py)
   ├──► SQLite History (backend/guardian.db via backend/database.py)
   └──► WebSocket (/ws) + REST API ──► Single-Page Dashboard (frontend/)
```

---

## 2. Audit of Existing Notebooks & Model Decision

Before training any new models, all four existing notebooks in the workspace were inspected:

| Notebook | Dataset / Source | Findings | Reusable Saved Model? |
| :--- | :--- | :--- | :--- |
| [notebooks/guardian-angel.ipynb](notebooks/guardian-angel.ipynb) | `sisfall-enhanced` (`/kaggle/input/...`, 200 Hz, 3 classes) | 1D SeparableCNN + Attention-RNN ensemble (86,249 params). Reported 98.09% acc, 0.7442 macro-F1, 90.13% Fall recall (`94.33%` pre-tuning). | No — weights saved only on Kaggle `/kaggle/working/`, and expects 200 Hz SisFall-Enhanced scaling. |
| [notebooks/sisfall-wearable-fall-detection-ml.ipynb](notebooks/sisfall-wearable-fall-detection-ml.ipynb) | `sisfall-enhanced` (`/kaggle/input/...`) | **Critical reshape bug:** loaded one-hot `y` `(77871, 3)` as 1D `(233613,)` and reshaped `X` `(77871, 256, 6)` into `(233613, 512)`, corrupting window alignment and labels. | No — invalid results due to reshape bug. |
| [notebooks/sisfall-3class.ipynb](notebooks/sisfall-3class.ipynb) | `sisfall-enhanced` + raw SisFall | Data-preparation script only; no model training; inherits the same `(233613, 512)` reshape assumption. | No — prep script only. |
| [notebooks/labwork-3-ml-and-dm-ii-classification-i.ipynb](notebooks/labwork-3-ml-and-dm-ii-classification-i.ipynb) | Iris, Seeds, Wine, and UCI HAR (`561` features via official UCI zip URL) | Academic KNN & Perceptron lab; Perceptron on UCI HAR achieved `16.83%` test accuracy. | No — academic baseline only, but provided the official UCI HAR download URL. |

### Decision (Case C — Train Compatible Models Locally)
Because no saved models existed locally and the MPU6050 streams **6 raw axes at 50 Hz** (`ax, ay, az` in `g`; `gx, gy, gz` in `rad/s`), we built a unified 50 Hz pipeline (`backend/preprocessing.py`) used identically during both training and real-time inference:
1. **Activity Recognition (`models/activity_model.pkl`):** Trained on **UCI HAR raw `Inertial Signals`** (`total_acc_{x,y,z}` + `body_gyro_{x,y,z}` @ 50 Hz, 128 samples/window), preserving the official subject-disjoint split (21 train subjects vs. 9 test subjects, **0 overlap**).
2. **Fall Detection (`models/fall_model.pkl`):** Trained on **Raw SisFall** (ADXL345 converted to `g`, ITG3200 converted to `rad/s`, downsampled `200 Hz → 50 Hz`), extracting impact-centered fall windows (`F*.txt`) and non-overlapping ADL windows (`D*.txt`) with a strict **subject-disjoint split** (28 train subjects vs. 10 test subjects, **0 overlap**).

---

## 3. Datasets & Actual Measured Evaluation Results

### Activity Recognition — UCI HAR Dataset (Held-Out 9 Test Subjects, 2,947 Windows)

Train set: `7,352` windows (21 subjects) | Test set: `2,947` windows (9 subjects) | Features: `105`

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SVM (RBF) — Selected** | **0.9203** | **0.9218** | **0.9192** | **0.9200** | **0.9202** |
| XGBoost | 0.9121 | 0.9148 | 0.9093 | 0.9106 | 0.9117 |
| Random Forest | 0.8941 | 0.8963 | 0.8910 | 0.8925 | 0.8940 |
| KNN (k=7) | 0.8663 | 0.8754 | 0.8618 | 0.8636 | 0.8654 |
| Decision Tree | 0.8605 | 0.8605 | 0.8557 | 0.8569 | 0.8600 |

- Saved report: [models/reports/activity_classification_report.txt](models/reports/activity_classification_report.txt)
- Confusion matrix: [models/reports/activity_confusion_matrix.png](models/reports/activity_confusion_matrix.png)

### Fall Detection — Raw SisFall @ 50 Hz (Held-Out 10 Test Subjects, 5,421 Windows)

Train set: `15,695` windows (`4,044` Fall / `11,651` Non-Fall, 28 subjects) | Test set: `5,421` windows (`1,350` Fall / `4,071` Non-Fall, 10 subjects)

| Model | Accuracy | Fall Precision | **Fall Recall** | Fall F1 | False Negatives (FN) | False Positives (FP) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost — Selected** | **0.9993** | **1.0000** | **0.9970** | **0.9985** | **4** | **0** |
| Random Forest | 0.9989 | 1.0000 | 0.9956 | 0.9978 | 6 | 0 |
| KNN (k=7) | 0.9987 | 0.9993 | 0.9956 | 0.9974 | 6 | 1 |
| SVM (RBF) | 0.9982 | 1.0000 | 0.9926 | 0.9963 | 10 | 0 |
| Decision Tree | 0.9924 | 0.9802 | 0.9896 | 0.9849 | 14 | 27 |

- Saved report: [models/reports/fall_classification_report.txt](models/reports/fall_classification_report.txt)
- Confusion matrix: [models/reports/fall_confusion_matrix.png](models/reports/fall_confusion_matrix.png)

---

## 4. Installation & Running the Prototype

### Prerequisites
- Python 3.12+
- Arduino IDE (for uploading firmware to ESP32)

### Setup
```bash
pip install -r requirements.txt
```

*(Optional — only needed if you want to re-download datasets or retrain models; pre-trained `.pkl` models are already included in `models/`):*
```bash
python ml/download_datasets.py
python ml/train_activity_model.py
python ml/train_fall_model.py
```

### Start the Backend & Open the Dashboard
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open your browser at: **http://127.0.0.1:8000**

---

## 5. Hardware Setup (ESP32 + MPU6050)

### Wiring Table

| MPU6050 (GY-521) Pin | ESP32 Pin | Purpose |
| :--- | :--- | :--- |
| `VCC` | `3.3V` | Power supply (3.3 V logic) |
| `GND` | `GND` | Common ground |
| `SCL` | `GPIO 22` | I2C Clock (400 kHz) |
| `SDA` | `GPIO 21` | I2C Data |
| `AD0` | `GND` *(optional)* | Selects I2C address `0x68` (`0x69` if tied to `3.3V`) |

### Upload Firmware
1. Open [hardware/esp32_sensor.ino](hardware/esp32_sensor.ino) in Arduino IDE (no extra third-party MPU6050 library required; uses built-in `Wire.h`).
2. Select your **ESP32 Dev Module** board and COM port.
3. Click **Upload**, then close the Arduino Serial Monitor so Python can open the COM port.

---

## 6. Switching Between DEMO Mode and LIVE Hardware Mode

- **DEMO Mode (Default):** Starts automatically if no ESP32 is connected. Generates clearly labeled simulated 50 Hz sensor streams (`mode: "DEMO"`, `simulated: true`) and lets you trigger `Auto Cycle`, `Walking`, `Standing`, `Sitting`, `Laying`, or `Trigger Simulated Fall` directly from the dashboard.
- **LIVE Hardware Mode:**
  1. Connect your ESP32 via USB.
  2. In the dashboard **System Information** panel, click **Refresh** next to the serial port dropdown, select your ESP32 COM port, and click **Connect LIVE Hardware** (or call `POST /api/mode` with `{"mode": "LIVE", "port": "COM3"}`).
  3. Switching back to **Use DEMO Mode** closes the serial port cleanly.

### Safe Testing Procedure
- **Never** ask anyone to intentionally fall or perform hazardous movements.
- To test `LIVE` fall detection safely, hold the secured ESP32 + MPU6050 unit in your hand or strap it to a soft cushion and drop/toss it gently onto a **thick pillow or mattress** from ~40–60 cm height so it experiences brief free-fall, cushion impact, and a change in resting orientation.

---

## 7. API Endpoints

- `GET /` — Single-page Guardian dashboard
- `GET /api/status` — Backend, model, hardware, buffer fill, and operating mode status
- `GET /api/current-reading` — Latest 6-axis sensor reading (`ax, ay, az, gx, gy, gz`, `simulated`)
- `GET /api/prediction` — Latest activity prediction, confidence, and debounced fall status
- `GET /api/history?limit=50` — Recent predictions stored in SQLite (`backend/guardian.db`)
- `GET /api/ports` — Detected USB serial ports
- `POST /api/mode` — Switch between `DEMO` and `LIVE` (`{"mode": "LIVE", "port": "COM3"}`)
- `POST /api/demo/scenario` — Select simulated demo activity (`auto`, `walking`, `standing`, `sitting`, `laying`, `fall`)
- `POST /api/fall/acknowledge` — Clear the active fall alert banner
- `WS /ws` — Real-time telemetry stream

CORS defaults to `http://127.0.0.1:8000` and `http://localhost:8000` (override with `GUARDIAN_CORS_ORIGINS` comma-separated environment variable if needed).

---

## 8. Project Structure & Arabic Study Guides

- **Presentation Script & Doctor Q&A (Arabic):** [docs/PRESENTATION_GUIDE_AR.md](docs/PRESENTATION_GUIDE_AR.md)
- **File-by-File Code Walkthrough (Arabic):** [docs/CODE_WALKTHROUGH_AR.md](docs/CODE_WALKTHROUGH_AR.md)

```text
dsp watch/
├── notebooks/               # Original reference Kaggle notebooks
├── ml/                      # download_datasets.py, train_activity_model.py, train_fall_model.py
├── models/                  # Trained .pkl models, scalers, and evaluation reports
├── hardware/                # esp32_sensor.ino (50 Hz I2C MPU6050 firmware)
├── backend/                 # 5 clean files: preprocessing, database, sensor, prediction, main
├── frontend/                # 3 clean files: index.html, style.css, script.js
├── docs/                    # Arabic presentation & code walkthrough guides + plans
└── tests/                   # Pytest unit & integration suite
```

---

## 9. Known Limitations & Future Improvements

- **Sensor Mounting & Axis Orientation:** UCI HAR was recorded with a waist-mounted smartphone (`+X` roughly vertical), while SisFall was recorded with a waist-mounted sensor module (`-Y` roughly vertical). Rotating the MPU6050 to a different body location (e.g., wrist) can shift per-axis means relative to UCI HAR activity classes, even though magnitude/frequency/tilt features help fall detection generalize.
- **Sampling Rate & Filtering:** SisFall (`200 Hz`) is downsampled to `50 Hz` and the MPU6050 DLPF is configured to `21 Hz` to avoid aliasing; future work can add gravity/body linear separation (`0.3 Hz` high-pass) calibrated per user.
- **Wireless Transport:** `hardware/esp32_sensor.ino` uses USB Serial for reliable debugging and includes an `#define ENABLE_WIFI 0` hook ready for future Wi-Fi HTTP/WebSocket streaming.
