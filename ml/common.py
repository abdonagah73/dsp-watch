"""Shared plotting, reporting, and estimator helpers for ML training scripts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC


def build_calibrated_svc(
    c_value: float,
    *,
    class_weight: str | None = None,
    random_state: int = 42,
) -> CalibratedClassifierCV:
    """Build an RBF SVC wrapped in CalibratedClassifierCV (sklearn >= 1.9 compatible)."""
    base = SVC(
        kernel="rbf",
        C=c_value,
        class_weight=class_weight,
        random_state=random_state,
    )
    return CalibratedClassifierCV(base, cv=3, ensemble=False)


def save_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    out_path: Path,
    *,
    figsize: tuple[float, float] = (7, 5.5),
    rotate_xticks: int = 0,
) -> None:
    """Render and save a clean confusion matrix heatmap."""
    plt.figure(figsize=figsize)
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
    if rotate_xticks:
        plt.xticks(rotation=rotate_xticks, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def save_training_reports(
    *,
    reports_dir: Path,
    prefix: str,
    comparison_payload: dict[str, Any],
    best_name: str,
    classification_text: str,
    cm: np.ndarray,
    labels: list[str],
    cm_title: str,
    figsize: tuple[float, float] = (7, 5.5),
    rotate_xticks: int = 0,
) -> None:
    """Persist JSON comparison, text classification report, and confusion matrix PNG."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / f"{prefix}_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2), encoding="utf-8"
    )
    (reports_dir / f"{prefix}_classification_report.txt").write_text(
        f"Best Model: {best_name}\n\n{classification_text}\n"
        f"Confusion Matrix:\n{cm}\n",
        encoding="utf-8",
    )
    save_confusion_matrix(
        cm,
        labels,
        cm_title,
        reports_dir / f"{prefix}_confusion_matrix.png",
        figsize=figsize,
        rotate_xticks=rotate_xticks,
    )
