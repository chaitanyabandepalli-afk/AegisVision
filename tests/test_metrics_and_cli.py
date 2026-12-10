from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from aegisvision.metrics import evaluate_binary, select_threshold


ROOT = Path(__file__).resolve().parents[1]


def test_evaluate_binary_metrics_and_single_class():
    actual = np.array([0, 0, 1, 1])
    probability = np.array([0.1, 0.6, 0.3, 0.9])

    metrics = evaluate_binary(actual, probability, threshold=0.5)
    assert metrics["accuracy"] == 0.5
    assert metrics["balanced_accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["roc_auc"] == 0.75
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]

    single_class = evaluate_binary(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.6]), threshold=0.5)
    assert single_class["roc_auc"] is None
    assert single_class["accuracy"] == 2 / 3


def test_select_threshold_maximizes_balanced_accuracy():
    actual = np.array([0, 0, 0, 1, 1, 1])
    probability = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

    threshold = select_threshold(actual, probability)
    assert 0.3 < threshold <= 0.7


def test_cli_help():
    completed = subprocess.run(
        [sys.executable, "-m", "aegisvision.cli", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0
    for command in ("validate-dataset", "build-manifest", "train", "robustness", "serve", "test"):
        assert command in completed.stdout
