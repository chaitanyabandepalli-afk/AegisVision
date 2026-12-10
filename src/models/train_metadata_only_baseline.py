
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "reports" / "file_resolution_bias_analysis.csv"
OUTPUT = ROOT / "reports" / "metadata_only_baseline_metrics.csv"
PREDICTIONS = ROOT / "reports" / "metadata_only_predictions.csv"

df = pd.read_csv(INPUT)

print("Total images:", len(df))
print("\nLabel distribution:")
print(df["label"].value_counts())

features = [
    "width",
    "height",
    "aspect_ratio",
    "pixel_count",
    "file_size_bytes"
]

X = df[features]
y = df["label"].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

print("\nTraining metadata-only Random Forest...")

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, predictions)
balanced_accuracy = balanced_accuracy_score(y_test, predictions)
auc = roc_auc_score(y_test, probabilities)

print("\n===== METADATA-ONLY BASELINE =====")
print("Accuracy:", round(accuracy, 4))
print("Balanced Accuracy:", round(balanced_accuracy, 4))
print("ROC AUC:", round(auc, 4))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, predictions))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, predictions))

importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print("\n===== FEATURE IMPORTANCE =====")
print(importance.to_string(index=False))

metrics = pd.DataFrame([{
    "experiment": "Metadata Only Random Forest",
    "images": len(df),
    "accuracy": accuracy,
    "balanced_accuracy": balanced_accuracy,
    "roc_auc": auc
}])

metrics.to_csv(OUTPUT, index=False)

prediction_df = pd.DataFrame({
    "image_id": df.loc[X_test.index, "image_id"].values,
    "actual_label": y_test.values,
    "predicted_label": predictions,
    "fake_probability": probabilities
})

prediction_df.to_csv(PREDICTIONS, index=False)

print("\nMetrics saved to:", OUTPUT)
print("Predictions saved to:", PREDICTIONS)
