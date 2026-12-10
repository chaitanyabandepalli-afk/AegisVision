from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_binary(actual: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    predicted = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(actual, predicted)),
        "precision": float(precision_score(actual, predicted, zero_division=0)),
        "recall": float(recall_score(actual, predicted, zero_division=0)),
        "f1": float(f1_score(actual, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(actual, probability))
        if len(np.unique(actual)) > 1
        else None,
        "threshold": float(threshold),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=[0, 1]).tolist(),
    }


def select_threshold(actual: np.ndarray, probability: np.ndarray) -> float:
    thresholds = np.linspace(0.05, 0.95, 181)
    scores = []
    for threshold in thresholds:
        predicted = (probability >= threshold).astype(int)
        scores.append(balanced_accuracy_score(actual, predicted))
    best = int(np.argmax(scores))
    return float(thresholds[best])
