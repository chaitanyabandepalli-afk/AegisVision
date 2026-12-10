
import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.metrics import accuracy_score, confusion_matrix

# ----------------------------------------
# 1. Load trained model
# ----------------------------------------

model = joblib.load(
    "models/hybrid_logistic_regression.joblib"
)

# ----------------------------------------
# 2. Load validation features
# ----------------------------------------

data = np.load(
    "data/processed/hybrid_features.npz"
)

X_val = data["X_val"]
y_val = data["y_val"].astype(str)

# ----------------------------------------
# 3. Load validation image metadata
# ----------------------------------------

df = pd.read_csv(
    "data/manifests/image_metadata.csv"
)

val_df = df[
    df["split"] == "validation"
].copy()

val_df = val_df.reset_index(drop=True)

# Confirm alignment before analyzing errors
if len(val_df) != len(X_val):
    raise ValueError(
        "Validation metadata and feature counts differ!"
    )

if not np.array_equal(
    val_df["label"].astype(str).to_numpy(),
    y_val
):
    raise ValueError(
        "Validation label order mismatch!"
    )

# ----------------------------------------
# 4. Predict validation images
# ----------------------------------------

y_pred = model.predict(X_val)

fake_index = list(model.classes_).index("fake")

fake_probability = model.predict_proba(
    X_val
)[:, fake_index]

# ----------------------------------------
# 5. Build prediction report
# ----------------------------------------

report = val_df.copy()

report["true_label"] = y_val
report["predicted_label"] = y_pred
report["fake_probability"] = fake_probability

report["correct"] = (
    report["true_label"]
    == report["predicted_label"]
)

# ----------------------------------------
# 6. Separate incorrect predictions
# ----------------------------------------

errors = report[
    report["correct"] == False
].copy()

# ----------------------------------------
# 7. Save reports
# ----------------------------------------

output_dir = Path("reports")
output_dir.mkdir(
    parents=True,
    exist_ok=True
)

report.to_csv(
    output_dir / "hybrid_validation_predictions.csv",
    index=False
)

errors.to_csv(
    output_dir / "hybrid_validation_errors.csv",
    index=False
)

# ----------------------------------------
# 8. Display results
# ----------------------------------------

print("\n========== ERROR ANALYSIS ==========")

print("Validation images:", len(report))
print("Correct predictions:", report["correct"].sum())
print("Incorrect predictions:", len(errors))

print(
    "Accuracy:",
    accuracy_score(y_val, y_pred)
)

print("\nConfusion Matrix [real, fake]:")

print(
    confusion_matrix(
        y_val,
        y_pred,
        labels=["real", "fake"]
    )
)

print("\nIncorrect prediction breakdown:")

print(
    errors[
        ["file_path", "true_label",
         "predicted_label", "fake_probability"]
    ].to_string(index=False)
)

print("\nReports saved successfully!")
