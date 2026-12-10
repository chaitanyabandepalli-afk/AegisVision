
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Project root directory
ROOT = Path(__file__).resolve().parents[2]

# Model and feature file locations
experiments = {
    "Baseline": {
        "features": ROOT / "data/processed/baseline_features.npz",
        "model": ROOT / "models/baseline_logistic_regression.joblib"
    },
    "Residual": {
        "features": ROOT / "data/processed/residual_features.npz",
        "model": ROOT / "models/residual_logistic_regression.joblib"
    },
    "Hybrid": {
        "features": ROOT / "data/processed/hybrid_features.npz",
        "model": ROOT / "models/hybrid_logistic_regression.joblib"
    }
}

results = []
reference_y = None

for name, paths in experiments.items():

    print(f"\nEvaluating {name} model...")

    # Load validation features and labels
    data = np.load(paths["features"], allow_pickle=True)

    X_val = data["X_val"]
    y_val = data["y_val"]

    # Confirm labels match across experiments
    if reference_y is None:
        reference_y = y_val.copy()
    else:
        assert np.array_equal(reference_y, y_val), (
            "Validation labels/order do not match!"
        )

    # Load trained model
    model = joblib.load(paths["model"])
    print("Model classes:", model.classes_)
    print("Validation labels:", np.unique(y_val))

    # Convert labels to the format used during model training
    if set(model.classes_) == {0, 1}:
        y_true = (y_val == "fake").astype(int)
        fake_label = 1
    else:
        y_true = y_val
        fake_label = "fake"

    # Predict labels
    y_pred = model.predict(X_val)

    # Get probability for AI-generated class
    fake_index = list(model.classes_).index(fake_label)
    y_prob_fake = model.predict_proba(X_val)[:, fake_index]

    # Calculate metrics
    results.append({
        "Model": name,
        "Features": X_val.shape[1],
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(
            y_true, y_pred, pos_label=fake_label
        ),
        "Recall": recall_score(
            y_true, y_pred, pos_label=fake_label
        ),
        "F1 Score": f1_score(
            y_true, y_pred, pos_label=fake_label
        ),
        "ROC AUC": roc_auc_score(
            y_true == fake_label, y_prob_fake
        )
    })

# Create comparison table
comparison = pd.DataFrame(results)

# Save report
output_path = ROOT / "reports/feature_experiment_comparison.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
comparison.to_csv(output_path, index=False)

print("\n========== MODEL COMPARISON ==========")
print(comparison.round(4).to_string(index=False))

print(f"\nComparison saved to: {output_path}")
