
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Load standardized feature datasets
baseline = np.load(
    "data/processed/standardized_features.npz"
)

residual = np.load(
    "data/processed/standardized_residual_features.npz"
)

X_base = baseline["X"]
X_res = residual["X"]

y = baseline["y"]
split = baseline["split"]

# Verify row alignment
assert np.array_equal(y, residual["y"]), \
    "Label mismatch between feature datasets"

assert np.array_equal(split, residual["split"]), \
    "Split mismatch between feature datasets"

# Combine features
X_hybrid = np.concatenate(
    [X_base, X_res],
    axis=1
)

print("Baseline features:", X_base.shape[1])
print("Residual features:", X_res.shape[1])
print("Hybrid features:", X_hybrid.shape[1])

# Save combined standardized hybrid features
np.savez(
    "data/processed/standardized_hybrid_features.npz",
    X=X_hybrid,
    y=y,
    split=split
)

datasets = {
    "Baseline": X_base,
    "Residual": X_res,
    "Hybrid": X_hybrid
}

results = []
models = {}

for name, X in datasets.items():

    X_train = X[split == "train"]
    y_train = y[split == "train"]

    X_val = X[split == "validation"]
    y_val = y[split == "validation"]

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ])

    print(f"\nTraining {name} model...")

    model.fit(X_train, y_train)

    pred = model.predict(X_val)
    probabilities = model.predict_proba(X_val)

    classes = list(
        model.named_steps["classifier"].classes_
    )

    fake_index = classes.index("fake")
    fake_probability = probabilities[:, fake_index]

    result = {
        "Model": name,
        "Features": X.shape[1],
        "Validation Accuracy": accuracy_score(y_val, pred),
        "Validation Precision": precision_score(
            y_val, pred, pos_label="fake"
        ),
        "Validation Recall": recall_score(
            y_val, pred, pos_label="fake"
        ),
        "Validation F1": f1_score(
            y_val, pred, pos_label="fake"
        ),
        "Validation ROC-AUC": roc_auc_score(
            y_val == "fake", fake_probability
        )
    }

    results.append(result)
    models[name] = model

    print("Validation Accuracy:", result["Validation Accuracy"])
    print("Validation ROC-AUC:", result["Validation ROC-AUC"])

# Save models
Path("models").mkdir(exist_ok=True)

joblib.dump(
    models["Residual"],
    "models/standardized_residual_model.joblib"
)

joblib.dump(
    models["Hybrid"],
    "models/standardized_hybrid_model.joblib"
)

# Save comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/standardized_model_comparison.csv",
    index=False
)

print("\n========== STANDARDIZED MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nComparison saved!")
