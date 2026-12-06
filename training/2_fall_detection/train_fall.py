"""Step-by-step Fall Detection training script (Raw SisFall @ 50 Hz -> models/fall_model.pkl)."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

STAGE_DIR = Path(__file__).resolve().parent
ROOT_DIR = STAGE_DIR.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.preprocessing import WINDOW_SIZE, extract_features  # noqa: E402

SISFALL_DIR = STAGE_DIR / "dataset" / "SisFall_dataset"
RESULTS_DIR = STAGE_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"
MODELS_REPORTS_DIR = MODELS_DIR / "reports"

# Hardware conversion constants from SisFall Readme.txt:
# ADXL345 (+/-16g, 13-bit) -> g ; ITG3200 (+/-2000 deg/s, 16-bit) -> rad/s
ACC_SCALE_G = (2.0 * 16.0) / (2.0 ** 13)
GYRO_SCALE_RAD_S = ((2.0 * 2000.0) / (2.0 ** 16)) * (np.pi / 180.0)
DOWNSAMPLE_FACTOR = 4  # 200 Hz -> 50 Hz


def parse_sisfall_file(path: Path) -> np.ndarray | None:
    rows: list[list[float]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            cleaned = line.strip().rstrip(";")
            if not cleaned:
                continue
            parts = cleaned.split(",")
            if len(parts) < 6:
                continue
            try:
                rows.append([float(p) for p in parts[:6]])
            except ValueError:
                continue

    if len(rows) < WINDOW_SIZE * DOWNSAMPLE_FACTOR:
        return None
    arr = np.asarray(rows[::DOWNSAMPLE_FACTOR], dtype=np.float32)
    if len(arr) < WINDOW_SIZE:
        return None
    arr[:, :3] *= np.float32(ACC_SCALE_G)
    arr[:, 3:6] *= np.float32(GYRO_SCALE_RAD_S)
    return arr


def extract_trial_features(
    files_by_subject: dict[str, list[Path]], subjects: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    feat_rows, labels = [], []
    for subj in subjects:
        for fpath in sorted(files_by_subject[subj]):
            arr = parse_sisfall_file(fpath)
            if arr is None:
                continue
            if fpath.name.startswith("F"):
                acc_mag = np.linalg.norm(arr[:, :3], axis=1)
                peak_idx = int(np.argmax(acc_mag))
                for offset in (32, 64, 88):
                    start = int(np.clip(peak_idx - offset, 0, len(arr) - WINDOW_SIZE))
                    win = arr[start : start + WINDOW_SIZE]
                    if win.shape == (WINDOW_SIZE, 6):
                        feat_rows.append(extract_features(win).astype(np.float32))
                        labels.append(1)
            elif fpath.name.startswith("D"):
                stride = 256 if fpath.name.startswith(("D01", "D02", "D03", "D04")) else WINDOW_SIZE
                for start in range(0, len(arr) - WINDOW_SIZE + 1, stride):
                    win = arr[start : start + WINDOW_SIZE]
                    if win.shape == (WINDOW_SIZE, 6):
                        feat_rows.append(extract_features(win).astype(np.float32))
                        labels.append(0)
    return np.asarray(feat_rows, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def split_subjects(files_by_subject: dict[str, list[Path]]) -> tuple[list[str], list[str]]:
    rng = np.random.RandomState(42)
    sa_fall = sorted(s for s, fs in files_by_subject.items() if s.startswith("SA") and any(f.name.startswith("F") for f in fs))
    se_fall = sorted(s for s, fs in files_by_subject.items() if s.startswith("SE") and any(f.name.startswith("F") for f in fs))
    se_adl = sorted(s for s, fs in files_by_subject.items() if s.startswith("SE") and not any(f.name.startswith("F") for f in fs))

    train_subj, test_subj = [], []
    for group in (sa_fall, se_fall, se_adl):
        if not group:
            continue
        arr = np.array(group)
        rng.shuffle(arr)
        n_test = max(1, int(round(len(arr) * 0.25))) if len(arr) > 1 else 0
        test_subj.extend(arr[:n_test].tolist())
        train_subj.extend(arr[n_test:].tolist())
    assert not (set(train_subj) & set(test_subj))
    return sorted(train_subj), sorted(test_subj)


def main() -> int:
    txt_files = [
        p for p in SISFALL_DIR.rglob("*.txt")
        if p.name.startswith(("D", "F")) and "_" in p.name
    ] if SISFALL_DIR.exists() else []
    if not txt_files:
        raise FileNotFoundError(f"SisFall dataset not found at {SISFALL_DIR}.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    files_by_subject: dict[str, list[Path]] = defaultdict(list)
    for p in txt_files:
        parts = p.name.split("_")
        if len(parts) >= 2:
            files_by_subject[parts[1]].append(p)

    train_subj, test_subj = split_subjects(files_by_subject)
    print(f"1. Subject-disjoint split -> Train={len(train_subj)} subjects, Test={len(test_subj)} subjects")

    print("2. Streaming 50 Hz windows & extracting 105 features...")
    X_feat_tr, y_train = extract_trial_features(files_by_subject, train_subj)
    X_feat_te, y_test = extract_trial_features(files_by_subject, test_subj)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_feat_tr)
    X_test = scaler.transform(X_feat_te)
    pos_weight = max(1, int((y_train == 0).sum())) / max(1, int((y_train == 1).sum()))

    models = {
        "Random Forest": RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=42),
        "SVM (RBF)": CalibratedClassifierCV(
            SVC(kernel="rbf", C=5.0, class_weight="balanced", random_state=42), cv=3, ensemble=False
        ),
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            scale_pos_weight=pos_weight, random_state=42, n_jobs=-1, eval_metric="logloss",
        ),
    }

    results, trained_models, reports_text, cms = [], {}, {}, {}
    print("3. Training & comparing 5 fall classifiers...")
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        fall_p = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        fall_r = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        fall_f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

        trained_models[name] = clf
        reports_text[name] = classification_report(y_test, y_pred, target_names=["Non-Fall", "Fall"], digits=4, zero_division=0)
        cms[name] = cm
        results.append({
            "model": name, "accuracy": round(acc, 4), "fall_precision": round(fall_p, 4),
            "fall_recall": round(fall_r, 4), "fall_f1": round(fall_f1, 4),
            "true_positives": tp, "false_negatives": fn, "false_positives": fp, "true_negatives": tn,
        })
        print(f"   {name:15s} | Acc={acc:.4f} | Fall-R={fall_r:.4f} | FN={fn} | FP={fp}")

    eligible = [r for r in results if float(r["fall_recall"]) >= 0.90]
    best_row = sorted(eligible or results, key=lambda r: (r["fall_f1"], r["fall_recall"]), reverse=True)[0]
    best_name = str(best_row["model"])
    print(f"\n4. Saving final model ({best_name}) -> models/fall_model.pkl")

    joblib.dump(trained_models[best_name], MODELS_DIR / "fall_model.pkl", compress=3)
    joblib.dump(scaler, MODELS_DIR / "fall_scaler.pkl", compress=3)

    payload = {
        "dataset": "SisFall Raw Dataset (ADXL345 + ITG3200 converted to g and rad/s, downsampled 200Hz->50Hz)",
        "train_windows": int(len(y_train)),
        "test_windows": int(len(y_test)),
        "train_subjects": train_subj,
        "test_subjects": test_subj,
        "selected_model": best_name,
        "fall_threshold": 0.5,
        "comparison": results,
        "confusion_matrix": cms[best_name].tolist(),
        "labels": ["Non-Fall", "Fall"],
    }
    report_txt = f"Best Model: {best_name}\n\n{reports_text[best_name]}\nConfusion Matrix:\n{cms[best_name]}\n"

    for out_dir in (RESULTS_DIR, MODELS_REPORTS_DIR):
        (out_dir / "fall_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (out_dir / "fall_classification_report.txt").write_text(report_txt, encoding="utf-8")
        plt.figure(figsize=(6, 5))
        sns.heatmap(cms[best_name], annot=True, fmt="d", cmap="Blues", xticklabels=["Non-Fall", "Fall"], yticklabels=["Non-Fall", "Fall"])
        plt.title(f"SisFall Fall Detection — {best_name} (Recall={best_row['fall_recall']:.2%})")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        plt.savefig(out_dir / "fall_confusion_matrix.png", dpi=180)
        plt.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
