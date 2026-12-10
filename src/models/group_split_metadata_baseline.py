
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[2]

manifest_path = (
    ROOT / "data" / "manifests"
    / "aegisvision_group_experiment_manifest.csv"
)

report_path = (
    ROOT / "reports"
    / "group_split_metadata_baseline_metrics.csv"
)

df = pd.read_csv(manifest_path)

df = df[df["experiment_split"].isin(
    ["train", "validation", "test"]
)].copy()

dimensions_path = (
    ROOT / "reports"
    / "group_experiment_image_dimensions.csv"
)

dimensions = pd.read_csv(dimensions_path)

df = df.merge(
    dimensions[
        [
            "image_id", "width", "height",
            "pixel_count", "aspect_ratio",
            "is_square", "format"
        ]
    ],
    on="image_id",
    how="inner"
)

numeric_features = [
    "width",
    "height",
    "pixel_count",
    "aspect_ratio",
    "is_square"
]

categorical_features = ["format"]

X_train = df[df["experiment_split"] == "train"]
X_val = df[df["experiment_split"] == "validation"]
X_test = df[df["experiment_split"] == "test"]

y_train = X_train["label"]
y_val = X_val["label"]
y_test = X_test["label"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]),
            numeric_features
        ),
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore"))
            ]),
            categorical_features
        )
    ]
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

model.fit(X_train, y_train)

print("\n========== METADATA BASELINE ==========")

for name, subset, labels in [
    ("TRAIN", X_train, y_train),
    ("VALIDATION", X_val, y_val),
    ("TEST", X_test, y_test)
]:
    predictions = model.predict(subset)
    probabilities = model.predict_proba(subset)[:, 1]

    print(f"\n--- {name} ---")
    print("Accuracy:", round(accuracy_score(labels, predictions), 4))
    print(
        "Balanced accuracy:",
        round(balanced_accuracy_score(labels, predictions), 4)
    )
    print("ROC-AUC:", round(roc_auc_score(labels, probabilities), 4))
    print("Confusion matrix:")
    print(confusion_matrix(labels, predictions))
    print(classification_report(labels, predictions, digits=4))

results = []

for name, subset, labels in [
    ("train", X_train, y_train),
    ("validation", X_val, y_val),
    ("test", X_test, y_test)
]:
    predictions = model.predict(subset)
    probabilities = model.predict_proba(subset)[:, 1]

    results.append({
        "split": name,
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "roc_auc": roc_auc_score(labels, probabilities)
    })

report_path.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(results).to_csv(report_path, index=False)

print("\nMetrics saved to:")
print(report_path)
