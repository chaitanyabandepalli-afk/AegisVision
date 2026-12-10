
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = ROOT / "reports" / "group_split_visual_only_predictions.csv"
REPORTS_DIR = ROOT / "reports"

df = pd.read_csv(PREDICTIONS_PATH)

# Keep only held-out evaluation data
df = df[df["experiment_split"].isin(["validation", "test"])].copy()

# Ensure labels are numeric
df["actual_label"] = df["actual_label"].astype(int)
df["predicted_label"] = df["predicted_label"].astype(int)
df["fake_probability"] = pd.to_numeric(df["fake_probability"])

df["correct_prediction"] = (
    df["actual_label"] == df["predicted_label"]
)

# Confidence = probability assigned to the predicted class
df["prediction_confidence"] = np.where(
    df["predicted_label"] == 1,
    df["fake_probability"],
    1 - df["fake_probability"]
)

# Confidence bands
df["confidence_band"] = pd.cut(
    df["prediction_confidence"],
    bins=[0, 0.60, 0.80, 0.90, 1.000001],
    labels=["Low (<=60%)", "Moderate (60-80%)",
            "High (80-90%)", "Very high (>90%)"],
    include_lowest=True
)

# --------------------------------------------------
# 1. GROUP-WISE PERFORMANCE
# --------------------------------------------------
group_rows = []

for (split, group), part in df.groupby(
    ["experiment_split", "generator_group"],
    observed=True
):
    group_rows.append({
        "split": split,
        "generator_group": group,
        "sample_count": len(part),
        "accuracy": accuracy_score(
            part["actual_label"], part["predicted_label"]
        ),
        "balanced_accuracy": balanced_accuracy_score(
            part["actual_label"], part["predicted_label"]
        ),
        "real_count": int((part["actual_label"] == 0).sum()),
        "fake_count": int((part["actual_label"] == 1).sum()),
        "correct": int(part["correct_prediction"].sum()),
        "incorrect": int((~part["correct_prediction"]).sum()),
        "false_positives": int(
            ((part["actual_label"] == 0) &
             (part["predicted_label"] == 1)).sum()
        ),
        "false_negatives": int(
            ((part["actual_label"] == 1) &
             (part["predicted_label"] == 0)).sum()
        ),
        "mean_confidence": part["prediction_confidence"].mean(),
        "mean_confidence_on_errors": (
            part.loc[~part["correct_prediction"],
                    "prediction_confidence"].mean()
        )
    })

group_report = pd.DataFrame(group_rows)
group_report = group_report.sort_values(
    ["split", "accuracy"]
)

print("\n========== GROUP-WISE PERFORMANCE ==========")
print(group_report.to_string(index=False))

group_report.to_csv(
    REPORTS_DIR / "task2h_group_performance.csv",
    index=False
)

# --------------------------------------------------
# 2. CONFIDENCE BAND ANALYSIS
# --------------------------------------------------
confidence_report = (
    df.groupby(
        ["experiment_split", "confidence_band"],
        observed=False
    )
    .agg(
        image_count=("image_id", "count"),
        accuracy=("correct_prediction", "mean"),
        mean_confidence=("prediction_confidence", "mean")
    )
    .reset_index()
)

print("\n========== CONFIDENCE ANALYSIS ==========")
print(confidence_report.to_string(index=False))

confidence_report.to_csv(
    REPORTS_DIR / "task2h_confidence_analysis.csv",
    index=False
)

# --------------------------------------------------
# 3. HIGH-CONFIDENCE WRONG PREDICTIONS
# --------------------------------------------------
high_conf_errors = df[
    (~df["correct_prediction"]) &
    (df["prediction_confidence"] >= 0.80)
].copy()

high_conf_errors = high_conf_errors.sort_values(
    "prediction_confidence", ascending=False
)

print("\n========== HIGH-CONFIDENCE ERRORS ==========")
print("Total:", len(high_conf_errors))

print(
    high_conf_errors[
        [
            "image_id",
            "generator_group",
            "experiment_split",
            "actual_label",
            "predicted_label",
            "fake_probability",
            "prediction_confidence"
        ]
    ].head(30).to_string(index=False)
)

high_conf_errors.to_csv(
    REPORTS_DIR / "task2h_high_confidence_errors.csv",
    index=False
)

# --------------------------------------------------
# 4. SPLIT-WISE SUMMARY
# --------------------------------------------------
summary = (
    df.groupby("experiment_split")
    .agg(
        samples=("image_id", "count"),
        accuracy=("correct_prediction", "mean"),
        average_confidence=("prediction_confidence", "mean"),
        incorrect=("correct_prediction",
                   lambda x: int((~x).sum()))
    )
    .reset_index()
)

print("\n========== HELD-OUT SUMMARY ==========")
print(summary.to_string(index=False))

summary.to_csv(
    REPORTS_DIR / "task2h_heldout_summary.csv",
    index=False
)

print("\n==========================================")
print("TASK 2H ANALYSIS COMPLETED")
print("Reports saved in:", REPORTS_DIR)
print("==========================================")
