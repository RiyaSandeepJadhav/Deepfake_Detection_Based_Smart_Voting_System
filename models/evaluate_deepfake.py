
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from deepfake_model import predict_fake_probability

BASE = Path(__file__).resolve().parent.parent
TEST_DIR = BASE / "dataset" / "deepfake_dataset" / "test"
REAL_DIR = TEST_DIR / "real"
FAKE_DIR = TEST_DIR / "fake"
REPORT_DIR = BASE / "dataset" / "evaluation"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def load_images(folder: Path, label: int):
    items = []
    for file in sorted(folder.glob("**/*")):
        if not file.is_file():
            continue
        img = cv2.imread(str(file))
        if img is None:
            continue
        items.append((img, label))
    return items


def ensure_dataset() -> None:
    if not REAL_DIR.exists() or not FAKE_DIR.exists():
        raise FileNotFoundError(
            "Missing test dataset folders:\n"
            f"- {REAL_DIR}\n"
            f"- {FAKE_DIR}\n"
        )


def plot_confusion(cm: np.ndarray, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(2),
        yticks=np.arange(2),
        xticklabels=["Real", "Deepfake"],
        yticklabels=["Real", "Deepfake"],
        ylabel="True",
        xlabel="Predicted",
        title="Confusion Matrix",
    )
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def plot_roc(y_true: list[int], y_score: list[float], output: Path) -> float:
    auc = float(roc_auc_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"ROC AUC={auc:.4f}", linewidth=2)
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)
    return auc

def evaluate(threshold: float = 0.55) -> dict:
    ensure_dataset()

    rows = load_images(REAL_DIR, 0) + load_images(FAKE_DIR, 1)
    if not rows:
        raise RuntimeError("No test images found.")

    y_true: list[int] = []
    y_score: list[float] = []
    for image, label in rows:
        y_true.append(label)
        y_score.append(float(predict_fake_probability(image)))

    y_pred = [1 if p >= threshold else 0 for p in y_score]
    cm = confusion_matrix(y_true, y_pred)

    result = {
        "samples": len(rows),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }

    cm_path = REPORT_DIR / "confusion_matrix.png"
    roc_path = REPORT_DIR / "roc_curve.png"
    metrics_path = REPORT_DIR / "metrics.json"

    plot_confusion(cm, cm_path)
    result["roc_auc"] = plot_roc(y_true, y_score, roc_path)

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return {
        "metrics": result,
        "metrics_file": str(metrics_path),
        "confusion_matrix_file": str(cm_path),
        "roc_curve_file": str(roc_path),
    }


if __name__ == "__main__":
    report = evaluate()
    print(json.dumps(report, indent=2))
