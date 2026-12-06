"""Train, compare, and evaluate 5 ML classifiers on Raw SisFall @ 50 Hz.

Reads SisFall Readme.txt / raw subject trials (D*.txt ADL, F*.txt Fall),
converts ADXL345 ADC counts to g and ITG3200 ADC counts to rad/s, downsamples
200 Hz -> 50 Hz to match MPU6050, extracts impact-centered Fall windows
and non-overlapping ADL windows, splits strictly by Subject ID (zero leakage),
and selects the best model prioritizing Fall Detection Recall & Fall F1.
"""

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
    WINDOW_SIZE,
    extract_features,
)

SISFALL_DIR = ROOT_DIR / "datasets" / "SisFall"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = MODELS_DIR / "reports"

# SisFall hardware conversion constants (per SisFall Readme.txt):
# ADXL345: 13-bit resolution, +/-16g -> (2 * 16) / 2^13 = 32 / 8192 g/LSB
# ITG3200: 16-bit resolution, +/-2000 deg/s -> (2 * 2000) / 2^16 deg/s/LSB -> rad/s
ACC_SCALE_G = (2.0 * 16.0) / (2.0 ** 13)
GYRO_SCALE_RAD_S = ((2.0 * 2000.0) / (2.0 ** 16)) * (np.pi / 180.0)
DOWNSAMPLE_FACTOR = 4  # 200 Hz -> 50 Hz


def parse_sisfall_file(path: Path) -> np.ndarray | None:
    """Read a SisFall trial .txt file and convert cols 0..5 to [g, rad/s] @ 50 Hz."""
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
    """Stream 105-dim features per file (avoids holding all raw windows in RAM)."""
    feat_rows: list[np.ndarray] = []
    labels: list[int] = []

    for subj in subjects:
        for fpath in sorted(files_by_subject[subj]):
            fname = fpath.name
            arr = parse_sisfall_file(fpath)
            if arr is None:
                continue

            if fname.startswith("F"):
                acc_mag = np.linalg.norm(arr[:, :3], axis=1)
                peak_idx = int(np.argmax(acc_mag))
                for offset in (32, 64, 88):
                    start = int(np.clip(peak_idx - offset, 0, len(arr) - WINDOW_SIZE))
                    win = arr[start : start + WINDOW_SIZE]
                    if win.shape == (WINDOW_SIZE, 6):
                        feat_rows.append(extract_features(win).astype(np.float32))
                        labels.append(1)
            elif fname.startswith("D"):
                # 100s trials (D01-D04) use stride 256; shorter ADL trials use stride 128
                stride = 256 if fname.startswith(("D01", "D02", "D03", "D04")) else WINDOW_SIZE
                for start in range(0, len(arr) - WINDOW_SIZE + 1, stride):
                    win = arr[start : start + WINDOW_SIZE]
                    if win.shape == (WINDOW_SIZE, 6):
                        feat_rows.append(extract_features(win).astype(np.float32))
                        labels.append(0)

    return np.asarray(feat_rows, dtype=np.float32), np.asarray(labels, dtype=np.int64)


def split_subjects(files_by_subject: dict[str, list[Path]]) -> tuple[list[str], list[str]]:
    """Deterministic 75/25 subject-disjoint split across adult (SA) and elderly (SE) subjects."""
    rng = np.random.RandomState(42)

    sa_fall = sorted(
        s for s, files in files_by_subject.items()
        if s.startswith("SA") and any(f.name.startswith("F") for f in files)
    )
    se_fall = sorted(
        s for s, files in files_by_subject.items()
        if s.startswith("SE") and any(f.name.startswith("F") for f in files)
    )
    se_adl_only = sorted(
        s for s, files in files_by_subject.items()
        if s.startswith("SE") and not any(f.name.startswith("F") for f in files)
    )

    train_subj: list[str] = []
    test_subj: list[str] = []

    for group in (sa_fall, se_fall, se_adl_only):
        if not group:
            continue
        arr = np.array(group)
        rng.shuffle(arr)
        n_test = max(1, int(round(len(arr) * 0.25))) if len(arr) > 1 else 0
        test_subj.extend(arr[:n_test].tolist())
        train_subj.extend(arr[n_test:].tolist())

    assert not (set(train_subj) & set(test_subj)), "Subject overlap detected!"
    return sorted(train_subj), sorted(test_subj)


def save_confusion_matrix(cm: np.ndarray, title: str, out_path: Path) -> None:
    labels = ["Non-Fall", "Fall"]
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title(title)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main() -> int:
    txt_files = [
        p for p in SISFALL_DIR.rglob("*.txt")
        if p.name.startswith(("D", "F")) and "_" in p.name
    ] if SISFALL_DIR.exists() else []

    if not txt_files:
        print(f"SisFall dataset not found under {SISFALL_DIR}. Skipping ML fall model training.")
        return 1

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    files_by_subject: dict[str, list[Path]] = defaultdict(list)
    for p in txt_files:
        parts = p.name.split("_")
        if len(parts) >= 2:
            files_by_subject[parts[1]].append(p)

    train_subj, test_subj = split_subjects(files_by_subject)
    print(f"SisFall subjects -> Train ({len(train_subj)}): {train_subj}")
    print(f"SisFall subjects -> Test  ({len(test_subj)}): {test_subj}")

    print("Streaming 50 Hz windows and 105 shared features...")
    X_feat_tr, y_train = extract_trial_features(files_by_subject, train_subj)
    X_feat_te, y_test = extract_trial_features(files_by_subject, test_subj)

    print(
        f"Train windows: {len(y_train)} (Fall={int((y_train == 1).sum())}, Non-Fall={int((y_train == 0).sum())})"
    )
    print(
        f"Test  windows: {len(y_test)} (Fall={int((y_test == 1).sum())}, Non-Fall={int((y_test == 0).sum())})"
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_feat_tr)
    X_test = scaler.transform(X_feat_te)

    n_neg = max(1, int((y_train == 0).sum()))
    n_pos = max(1, int((y_train == 1).sum()))
    pos_weight = n_neg / n_pos

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=42
        ),
        "SVM (RBF)": SVC(
            kernel="rbf", C=5.0, class_weight="balanced", probability=True, random_state=42
        ),
        "KNN (k=7)": KNeighborsClassifier(
            n_neighbors=7, weights="distance", n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=pos_weight,
            random_state=42,
            n_jobs=-1,
            eval_metric="logloss",
        ),
    }

    results: list[dict[str, object]] = []
    trained_models: dict[str, object] = {}
    reports_text: dict[str, str] = {}
    cms: dict[str, np.ndarray] = {}

    print("\nEvaluating 5 fall classifiers on held-out test subjects...")
    for name, clf in models.items():
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        acc = float(accuracy_score(y_test, y_pred))
        fall_p = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        fall_r = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        fall_f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
        rep = classification_report(
            y_test, y_pred, target_names=["Non-Fall", "Fall"], digits=4, zero_division=0
        )

        trained_models[name] = clf
        reports_text[name] = rep
        cms[name] = cm
        results.append({
            "model": name,
            "accuracy": round(acc, 4),
            "fall_precision": round(fall_p, 4),
            "fall_recall": round(fall_r, 4),
            "fall_f1": round(fall_f1, 4),
            "true_positives": tp,
            "false_negatives": fn,
            "false_positives": fp,
            "true_negatives": tn,
        })
        print(
            f"  {name:15s} | Acc={acc:.4f} | Fall-P={fall_p:.4f} | "
            f"Fall-R={fall_r:.4f} | Fall-F1={fall_f1:.4f} | FN={fn} | FP={fp}"
        )

    # Prioritize Fall Recall >= 0.90 then highest Fall F1; else highest Fall Recall
    eligible = [r for r in results if float(r["fall_recall"]) >= 0.90]
    if eligible:
        eligible.sort(key=lambda r: (r["fall_f1"], r["fall_recall"]), reverse=True)
        best_row = eligible[0]
    else:
        results_sorted = sorted(
            results, key=lambda r: (r["fall_recall"], r["fall_f1"]), reverse=True
        )
        best_row = results_sorted[0]

    best_name = str(best_row["model"])
    best_model = trained_models[best_name]
    print(
        f"\nSelected best fall model: {best_name} "
        f"(Fall Recall={best_row['fall_recall']}, Fall F1={best_row['fall_f1']}, FN={best_row['false_negatives']})"
    )
    print(reports_text[best_name])

    joblib.dump(best_model, MODELS_DIR / "fall_model.pkl", compress=3)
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
    (REPORTS_DIR / "fall_comparison.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "fall_classification_report.txt").write_text(
        f"Best Model: {best_name}\n\n{reports_text[best_name]}\n"
        f"Confusion Matrix [[TN, FP], [FN, TP]]:\n{cms[best_name]}\n",
        encoding="utf-8",
    )
    save_confusion_matrix(
        cms[best_name],
        f"SisFall Fall Detection — {best_name} (Recall={best_row['fall_recall']:.2%})",
        REPORTS_DIR / "fall_confusion_matrix.png",
    )
    print("Saved fall_model.pkl, fall_scaler.pkl and reports.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
