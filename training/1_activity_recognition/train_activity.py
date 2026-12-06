"""Step-by-step Activity Recognition training script (UCI HAR -> models/activity_model.pkl)."""

from __future__ import annotations

import json
import sys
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

from backend.preprocessing import (  # noqa: E402
    ACTIVITY_LABELS,
    AXIS_NAMES,
    FEATURE_NAMES,
    SAMPLING_RATE,
    WINDOW_SIZE,
    extract_batch_features,
)

UCI_DIR = STAGE_DIR / "dataset" / "UCI HAR Dataset"
RESULTS_DIR = STAGE_DIR / "results"
MODELS_DIR = ROOT_DIR / "models"
MODELS_REPORTS_DIR = MODELS_DIR / "reports"

SIGNAL_FILES = [
    "total_acc_x",
    "total_acc_y",
    "total_acc_z",
    "body_gyro_x",
    "body_gyro_y",
    "body_gyro_z",
]


def load_uci_split(split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load raw 6-axis Inertial Signals (N, 128, 6), 0-based labels, and subject IDs."""
    split_dir = UCI_DIR / split
    sig_dir = split_dir / "Inertial Signals"
    channels = [np.loadtxt(sig_dir / f"{sig}_{split}.txt", dtype=np.float64) for sig in SIGNAL_FILES]
    windows = np.stack(channels, axis=-1)
    y = np.loadtxt(split_dir / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=np.int64)
    return windows, y, subjects


def build_models() -> dict[str, object]:
    return {
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "SVM (RBF)": CalibratedClassifierCV(
            SVC(kernel="rbf", C=10.0, random_state=42), cv=3, ensemble=False
        ),
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7, weights="distance", n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            eval_metric="mlogloss",
        ),
    }


def main() -> int:
    if not UCI_DIR.exists():
        raise FileNotFoundError(f"UCI HAR Dataset not found at {UCI_DIR}.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading UCI HAR raw 6-axis Inertial Signals...")
    X_raw_tr, y_train, subj_train = load_uci_split("train")
    X_raw_te, y_test, subj_test = load_uci_split("test")
    assert len(set(subj_train.tolist()) & set(subj_test.tolist())) == 0

    print("2. Extracting 105 shared features...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(extract_batch_features(X_raw_tr))
    X_test = scaler.transform(extract_batch_features(X_raw_te))

    results, trained_models, reports_text, cms = [], {}, {}, {}
    print("3. Training & comparing 5 classifiers...")
    for name, clf in build_models().items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        macro_p = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        macro_r = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

        trained_models[name] = clf
        reports_text[name] = classification_report(
            y_test, y_pred, target_names=ACTIVITY_LABELS, digits=4, zero_division=0
        )
        cms[name] = confusion_matrix(y_test, y_pred)
        results.append({
            "model": name,
            "accuracy": round(acc, 4),
            "macro_precision": round(macro_p, 4),
            "macro_recall": round(macro_r, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
        })
        print(f"   {name:15s} | Acc={acc:.4f} | Macro-F1={macro_f1:.4f}")

    results.sort(key=lambda r: (r["macro_f1"], r["accuracy"]), reverse=True)
    best_row = results[0]
    best_name = str(best_row["model"])
    best_model = trained_models[best_name]
    print(f"\n4. Saving final model ({best_name}) -> models/activity_model.pkl")

    joblib.dump(best_model, MODELS_DIR / "activity_model.pkl", compress=3)
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl", compress=3)
    joblib.dump(
        {
            "sampling_rate": SAMPLING_RATE,
            "window_size": WINDOW_SIZE,
            "feature_names": FEATURE_NAMES,
            "activity_labels": ACTIVITY_LABELS,
            "axis_names": AXIS_NAMES,
            "best_model_name": best_name,
            "test_metrics": best_row,
        },
        MODELS_DIR / "preprocessing.pkl",
        compress=3,
    )

    payload = {
        "dataset": "UCI HAR Dataset (raw 6-axis Inertial Signals @ 50 Hz)",
        "train_windows": int(len(y_train)),
        "test_windows": int(len(y_test)),
        "train_subjects": sorted(int(s) for s in set(subj_train)),
        "test_subjects": sorted(int(s) for s in set(subj_test)),
        "selected_model": best_name,
        "comparison": results,
        "confusion_matrix": cms[best_name].tolist(),
        "labels": ACTIVITY_LABELS,
    }
    report_txt = f"Best Model: {best_name}\n\n{reports_text[best_name]}\nConfusion Matrix:\n{cms[best_name]}\n"

    for out_dir in (RESULTS_DIR, MODELS_REPORTS_DIR):
        (out_dir / "activity_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        (out_dir / "activity_classification_report.txt").write_text(report_txt, encoding="utf-8")
        plt.figure(figsize=(8, 6.5))
        sns.heatmap(cms[best_name], annot=True, fmt="d", cmap="Blues", xticklabels=ACTIVITY_LABELS, yticklabels=ACTIVITY_LABELS)
        plt.title(f"UCI HAR Activity Recognition — {best_name} (Acc={best_row['accuracy']:.2%})")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.xticks(rotation=30, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(out_dir / "activity_confusion_matrix.png", dpi=180)
        plt.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
