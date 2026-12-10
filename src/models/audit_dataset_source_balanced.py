
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "reports" / "dataset_source_prediction_audit.csv"
OUTPUT = ROOT / "reports" / "balanced_source_audit.csv"

df = pd.read_csv(INPUT)

print("Original source counts:")
print(df["dataset_source"].value_counts())

# Select equal numbers from both sources
original = df[df["dataset_source"] == "AegisVision_Original"]
tigas = df[df["dataset_source"] == "TIGAS"]

balanced = pd.concat([
    original.sample(n=1000, random_state=42),
    tigas.sample(n=1000, random_state=42)
], ignore_index=True)

print("\nBalanced source counts:")
print(balanced["dataset_source"].value_counts())

features = [
    "width",
    "height",
    "aspect_ratio",
    "pixel_count",
    "file_size"
]

X = balanced[features]
y = balanced["dataset_source"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

print("\nTraining balanced Random Forest...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n===== BALANCED SOURCE AUDIT =====")
print("Accuracy:", round(accuracy_score(y_test, predictions), 4))
print("Balanced Accuracy:", round(
    balanced_accuracy_score(y_test, predictions), 4
))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, predictions))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, predictions))

print("\n===== FEATURE IMPORTANCE =====")
importance = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
}).sort_values("importance", ascending=False)

print(importance.to_string(index=False))

balanced.to_csv(OUTPUT, index=False)

print("\nBalanced audit data saved to:", OUTPUT)
