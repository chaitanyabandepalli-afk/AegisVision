
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = (
    ROOT / "data" / "manifests" /
    "aegisvision_group_experiment_preprocessed_manifest.csv"
)

REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

FEATURE_SIZE = (32, 32)

df = pd.read_csv(MANIFEST)
df = df[df["processing_status"] == "success"].copy()

def extract_features(path):
    with Image.open(path) as img:
        img = img.convert("RGB").resize(FEATURE_SIZE)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        return arr.flatten()

print("Extracting features...")
X = np.vstack([
    extract_features(p)
    for p in df["processed_path"]
])

y = df["label"].to_numpy()
splits = df["experiment_split"].to_numpy()

train = splits == "train"
val = splits == "validation"
test = splits == "test"

print("Feature shape:", X.shape)
print("Train:", train.sum())
print("Validation:", val.sum())
print("Test:", test.sum())

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
)

print("\nTraining Logistic Regression...")
model.fit(X[train], y[train])

results = []
prediction_rows = []

for split_name, mask in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    pred = model.predict(X[mask])
    prob = model.predict_proba(X[mask])[:, 1]
    actual = y[mask]

    acc = accuracy_score(actual, pred)
    bal_acc = balanced_accuracy_score(actual, pred)
    precision = precision_score(actual, pred, zero_division=0)
    recall = recall_score(actual, pred, zero_division=0)
    f1 = f1_score(actual, pred, zero_division=0)
    auc = roc_auc_score(actual, prob)
    cm = confusion_matrix(actual, pred)

    print(f"\n========== {split_name.upper()} ==========")
    print("Accuracy:", round(acc, 4))
    print("Balanced accuracy:", round(bal_acc, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))
    print("Confusion matrix:\n", cm)

    results.append({
        "split": split_name,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc
    })

    subset = df.loc[mask].copy()
    subset["actual_label"] = actual
    subset["predicted_label"] = pred
    subset["fake_probability"] = prob
    subset["correct_prediction"] = pred == actual

    prediction_rows.append(subset)

metrics = pd.DataFrame(results)
predictions = pd.concat(prediction_rows, ignore_index=True)

metrics.to_csv(
    REPORTS / "task2k_preprocessed_baseline_metrics.csv",
    index=False
)

predictions.to_csv(
    REPORTS / "task2k_preprocessed_baseline_predictions.csv",
    index=False
)

print("\nReports saved.")
print("Task 2K completed.")
