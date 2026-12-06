"""Train, compare, and evaluate 5 ML classifiers on UCI HAR raw 6-axis Inertial Signals.

Uses the exact shared preprocessing pipeline in backend/preprocessing.py
(50 Hz, 128-sample windows, 105 features) so live ESP32 + MPU6050 readings
match training features 1:1. Zero subject overlap between train (21 subjects)
and test (9 subjects).
"""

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

ROOT_DIR = Path(__file__).resolve().parent.parent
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

UCI_DIR = ROOT_DIR / "datasets" / "UCI HAR Dataset"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"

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

    channels = [
        np.loadtxt(sig_dir / f"{sig}_{split}.txt", dtype=np.float64)
        for sig in SIGNAL_FILES
    ]
    windows = np.stack(channels, axis=-1)
    y = np.loadtxt(split_dir / f"y_{split}.txt", dtype=np.int64) - 1
    subjects = np.loadtxt(split_dir / f"subject_{split}.txt", dtype=np.int64)
    return windows, y, subjects


def build_models() -> dict[str, object]:
    """Instantiate the 5 activity classifiers to compare."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "SVM (RBF)": SVC(
            kernel="rbf", C=10.0, probability=True, random_state=42
        ),
        "KNN (k=7)": KNeighborsClassifier(
            n_neighbors=7, weights="distance", n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            n_jobs=-1,
            eval_metric="mlogloss",
        ),
    }


def save_confusion_matrix(
    cm: np.ndarray, labels: list[str], title: str, out_path: Path
) -> None:
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Teal" if "Teal" in plt.colormaps() else "Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main() -> int:
    if not UCI_DIR.exists():
        raise FileNotFoundError(
            f"UCI HAR Dataset not found at {UCI_DIR}. Run ml/download_datasets.py first."
        )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading UCI HAR raw 6-axis Inertial Signals...")
    X_raw_tr, y_train, subj_train = load_uci_split("train")
    X_raw_te, y_test, subj_test = load_uci_split("test")

    overlap = set(subj_train.tolist()) & set(subj_test.tolist())
    assert len(overlap) == 0, f"Subject leakage detected: {overlap}"
    print(
        f"Train: {X_raw_tr.shape} ({len(set(subj_train))} subjects) | "
        f"Test: {X_raw_te.shape} ({len(set(subj_test))} subjects) | Overlap: 0"
    )

    print("Extracting 105 shared features...")
    X_feat_tr = extract_batch_features(X_raw_tr)
    X_feat_te = extract_batch_features(X_raw_te)

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_feat_tr)
    X_test = scaler.transform(X_feat_te)

    models = build_models()
    results: list[dict[str, object]] = []
    trained_models: dict[str, object] = {}
    reports_text: dict[str, str] = {}
    cms: dict[str, np.ndarray] = {}

    print("\nTraining and evaluating 5 classifiers on held-out test subjects...")
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        macro_p = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        macro_r = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        cm = confusion_matrix(y_test, y_pred)
        rep = classification_report(
            y_test, y_pred, target_names=ACTIVITY_LABELS, digits=4, zero_division=0
        )

        trained_models[name] = clf
        reports_text[name] = rep
        cms[name] = cm
        row = {
            "model": name,
            "accuracy": round(acc, 4),
            "macro_precision": round(macro_p, 4),
            "macro_recall": round(macro_r, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
        }
        results.append(row)
        print(
            f"  {name:15s} | Acc={acc:.4f} | P={macro_p:.4f} | "
            f"R={macro_r:.4f} | Macro-F1={macro_f1:.4f}"
        )

    results.sort(key=lambda r: (r["macro_f1"], r["accuracy"]), reverse=True)
    best_row = results[0]
    best_name = str(best_row["model"])
    best_model = trained_models[best_name]

    print(f"\nSelected best activity model: {best_name} (Macro-F1={best_row['macro_f1']})")
    print(reports_text[best_name])

    # Save model & preprocessing artifacts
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

    # Save reports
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
    (REPORTS_DIR / "activity_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "activity_classification_report.txt").write_text(
        f"Best Model: {best_name}\n\n{reports_text[best_name]}\n"
        f"Confusion Matrix:\n{cms[best_name]}\n",
        encoding="utf-8",
    )
    save_confusion_matrix(
        cms[best_name],
        ACTIVITY_LABELS,
        f"UCI HAR Activity Recognition — {best_name} (Acc={best_row['accuracy']:.2%})",
        REPORTS_DIR / "activity_confusion_matrix.png",
    )

    print("Saved activity_model.pkl, scaler.pkl, preprocessing.pkl and reports.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
