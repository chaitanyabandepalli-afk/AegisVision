
from pathlib import Path
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score
)
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]

manifest_path = ROOT / "data/manifests/aegisvision_group_experiment_manifest.csv"
dimensions_path = ROOT / "reports/group_experiment_image_dimensions.csv"

df = pd.read_csv(manifest_path)
dimensions = pd.read_csv(dimensions_path)

df = df[df["experiment_split"].isin(
    ["train", "validation", "test"]
)].copy()

df = df.merge(
    dimensions[
        ["image_id", "width", "height", "pixel_count",
         "aspect_ratio", "is_square", "format"]
    ],
    on="image_id",
    how="inner"
)

feature_sets = {
    "dimensions_only": [
        "width", "height", "pixel_count",
        "aspect_ratio", "is_square"
    ],
    "format_only": ["format"],
    "combined_metadata": [
        "width", "height", "pixel_count",
        "aspect_ratio", "is_square", "format"
    ]
}

train = df[df["experiment_split"] == "train"].copy()
val = df[df["experiment_split"] == "validation"].copy()
test = df[df["experiment_split"] == "test"].copy()

results = []

for feature_name, features in feature_sets.items():

    print(f"\n========== {feature_name.upper()} ==========")

    # Convert categorical values into numeric columns.
    X_train = pd.get_dummies(train[features], dtype=int)
    X_val = pd.get_dummies(val[features], dtype=int)
    X_test = pd.get_dummies(test[features], dtype=int)

    # Ensure identical feature columns for all splits.
    X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train, train["label"])

    for split_name, subset, X in [
        ("validation", val, X_val),
        ("test", test, X_test)
    ]:

        predictions = model.predict(X)
        probabilities = model.predict_proba(X)[:, 1]

        accuracy = accuracy_score(subset["label"], predictions)
        balanced_accuracy = balanced_accuracy_score(
            subset["label"], predictions
        )
        auc = roc_auc_score(subset["label"], probabilities)

        print(
            split_name,
            "| Accuracy:", round(accuracy, 4),
            "| Balanced accuracy:", round(balanced_accuracy, 4),
            "| ROC-AUC:", round(auc, 4)
        )

        results.append({
            "feature_set": feature_name,
            "split": split_name,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "roc_auc": auc
        })

output_path = ROOT / "reports/group_metadata_ablation_results.csv"

pd.DataFrame(results).to_csv(output_path, index=False)

print("\nResults saved to:")
print(output_path)
