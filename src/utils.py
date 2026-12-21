"""
Shared helpers used by all scripts.
- Fixed seed for reproducibility
- Metric calculation
- Simple experiment logger (appends to reports/experiments.csv)
"""

import csv
import os
import random
import time

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# Fixed settings used across the whole project
SEED = 42
LABELS = ["negative", "neutral", "positive"]  # index 0,1,2 matches label ids


def set_seed(seed=SEED):
    """Set random seeds so results are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    # Torch is optional here (train_ml does not need it)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        # Torch not installed or not available; that's fine
        pass


def compute_metrics(y_true, y_pred):
    """Return a dict of accuracy, macro precision/recall/F1 and per-class F1.

    Per-class F1 keys are: f1_negative, f1_neutral, f1_positive.
    """
    y_true = list(y_true)
    y_pred = list(y_pred)

    acc = accuracy_score(y_true, y_pred)
    # macro averages treat each class equally (important when classes are imbalanced)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    # per-class scores in label order 0=negative,1=neutral,2=positive
    _, _, f1_per_class, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], average=None, zero_division=0
    )

    metrics = {
        "accuracy": float(acc),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
        "f1_negative": float(f1_per_class[0]),
        "f1_neutral": float(f1_per_class[1]),
        "f1_positive": float(f1_per_class[2]),
    }
    return metrics


def log_experiment(name, config, split, metrics, seconds, csv_path="reports/experiments.csv"):
    """Append one experiment row to reports/experiments.csv.

    This is the single experiment-tracking table for the whole project.
    - name: short experiment name (e.g. "tfidf_logreg")
    - config: dict of settings (vectorizer, C, etc.)
    - split: which data was scored (e.g. "val")
    - metrics: dict returned by compute_metrics()
    - seconds: runtime in seconds
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    row = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "name": name,
        "split": split,
        "seconds": round(float(seconds), 3),
        "config": str(config),
    }
    # add metric columns (accuracy, f1_macro, per-class f1, ...)
    for k, v in metrics.items():
        row[k] = round(float(v), 6) if isinstance(v, (int, float)) else v

    file_exists = os.path.exists(csv_path)
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    return row
