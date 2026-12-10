
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "reports" / "file_resolution_bias_analysis.csv"
OUTPUT = ROOT / "reports" / "source_wise_metadata_audit.csv"

df = pd.read_csv(INPUT)

features = [
    "width",
    "height",
    "aspect_ratio",
    "pixel_count",
    "file_size_bytes"
]

results = []

for source in df["dataset_source"].unique():

    subset = df[df["dataset_source"] == source].copy()

    print("\n===================================")
    print("Dataset source:", source)
    print("Images:", len(subset))
    print("Label counts:")
    print(subset["label"].value_counts())
    print("===================================")

    X = subset[features]
    y = subset["label"].astype(int)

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

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)

    print("\nAccuracy:", round(accuracy, 4))
    print("Balanced Accuracy:", round(balanced_accuracy, 4))
    print("ROC AUC:", round(auc, 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    results.append({
        "dataset_source": source,
        "images": len(subset),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": auc
    })

result_df = pd.DataFrame(results)

result_df.to_csv(OUTPUT, index=False)

print("\n===== SOURCE-WISE COMPARISON =====")
print(result_df.to_string(index=False))

print("\nSaved report:")
print(OUTPUT)
