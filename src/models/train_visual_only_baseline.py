
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)


# ----------------------------------------
# 1. Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = ROOT / "data/features/visual_only_features.csv"

MODEL_PATH = ROOT / "models/visual_only_baseline.pkl"

REPORT_PATH = ROOT / "reports/visual_only_baseline_metrics.csv"

PREDICTION_PATH = ROOT / "reports/visual_only_baseline_predictions.csv"


# ----------------------------------------
# 2. Load extracted visual features
# ----------------------------------------

df = pd.read_csv(FEATURE_PATH)

print("Dataset loaded:", len(df), "images")


# ----------------------------------------
# 3. Separate bookkeeping columns
# ----------------------------------------

metadata_columns = ["image_id", "label", "split"]

feature_columns = [
    column
    for column in df.columns
    if column not in metadata_columns
]

X_train = df[df["split"] == "train"][feature_columns]
X_val = df[df["split"] == "validation"][feature_columns]
X_test = df[df["split"] == "test"][feature_columns]

y_train = (
    df[df["split"] == "train"]["label"]
    .map({"real": 0, "fake": 1})
)

y_val = (
    df[df["split"] == "validation"]["label"]
    .map({"real": 0, "fake": 1})
)

y_test = (
    df[df["split"] == "test"]["label"]
    .map({"real": 0, "fake": 1})
)

print("Visual feature count:", len(feature_columns))
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples:", len(X_test))


# ----------------------------------------
# 4. Build model pipeline
# ----------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ))
])


# ----------------------------------------
# 5. Train only on training data
# ----------------------------------------

print("\nTraining visual-only Logistic Regression...")

model.fit(X_train, y_train)

print("Training completed!")


# ----------------------------------------
# 6. Evaluate validation set
# ----------------------------------------

val_predictions = model.predict(X_val)

val_probabilities = model.predict_proba(X_val)[:, 1]

val_metrics = {
    "split": "validation",
    "accuracy": accuracy_score(y_val, val_predictions),
    "precision": precision_score(y_val, val_predictions),
    "recall": recall_score(y_val, val_predictions),
    "f1": f1_score(y_val, val_predictions),
    "roc_auc": roc_auc_score(y_val, val_probabilities)
}


# ----------------------------------------
# 7. Evaluate test set once
# ----------------------------------------

test_predictions = model.predict(X_test)

test_probabilities = model.predict_proba(X_test)[:, 1]

test_metrics = {
    "split": "test",
    "accuracy": accuracy_score(y_test, test_predictions),
    "precision": precision_score(y_test, test_predictions),
    "recall": recall_score(y_test, test_predictions),
    "f1": f1_score(y_test, test_predictions),
    "roc_auc": roc_auc_score(y_test, test_probabilities)
}


# ----------------------------------------
# 8. Print evaluation
# ----------------------------------------

print("\n========== VALIDATION RESULTS ==========")

for metric, value in val_metrics.items():
    if metric != "split":
        print(f"{metric.upper():10s}: {value:.4f}")


print("\n========== TEST RESULTS ==========")

for metric, value in test_metrics.items():
    if metric != "split":
        print(f"{metric.upper():10s}: {value:.4f}")


print("\n========== TEST CONFUSION MATRIX ==========")

print(
    confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )
)

print("\n========== TEST CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        test_predictions,
        labels=[0, 1],
        target_names=["real", "fake"],
        zero_division=0
    )
)


# ----------------------------------------
# 9. Save metrics
# ----------------------------------------

metrics_df = pd.DataFrame([
    val_metrics,
    test_metrics
])

REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

metrics_df.to_csv(
    REPORT_PATH,
    index=False
)


# ----------------------------------------
# 10. Save test predictions
# ----------------------------------------

test_df = df[df["split"] == "test"].copy()

test_df["actual_label"] = test_df["label"]

test_df["predicted_label"] = [
    "fake" if prediction == 1 else "real"
    for prediction in test_predictions
]

test_df["fake_probability"] = test_probabilities

test_df = test_df[
    [
        "image_id",
        "actual_label",
        "predicted_label",
        "fake_probability"
    ]
]

test_df.to_csv(
    PREDICTION_PATH,
    index=False
)


# ----------------------------------------
# 11. Save trained model
# ----------------------------------------

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

joblib.dump(
    model,
    MODEL_PATH
)


# ----------------------------------------
# 12. Final summary
# ----------------------------------------

print("\n========== SAVED OUTPUTS ==========")

print("Model:", MODEL_PATH)
print("Metrics:", REPORT_PATH)
print("Predictions:", PREDICTION_PATH)

print("\nVisual-only baseline evaluation completed!")
