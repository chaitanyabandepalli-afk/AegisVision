
from pathlib import Path

import pandas as pd
import numpy as np


# ----------------------------------------
# 1. Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

PREDICTIONS_PATH = (
    ROOT / "reports/visual_only_baseline_predictions.csv"
)

OUTPUT_PATH = (
    ROOT / "reports/visual_only_error_analysis.csv"
)


# ----------------------------------------
# 2. Load test predictions
# ----------------------------------------

df = pd.read_csv(PREDICTIONS_PATH)

print("Test predictions loaded:", len(df))


# ----------------------------------------
# 3. Identify prediction correctness
# ----------------------------------------

df["correct"] = (
    df["actual_label"] == df["predicted_label"]
)

df["error_type"] = np.where(
    df["correct"],
    "correct",
    np.where(
        df["actual_label"] == "real",
        "false_positive",
        "false_negative"
    )
)


# ----------------------------------------
# 4. Confidence analysis
# ----------------------------------------

df["confidence"] = np.where(
    df["predicted_label"] == "fake",
    df["fake_probability"],
    1 - df["fake_probability"]
)


# ----------------------------------------
# 5. Print overall results
# ----------------------------------------

print("\n========== ERROR DISTRIBUTION ==========")

print(df["error_type"].value_counts())


print("\n========== CORRECTNESS ==========")

print(
    "Correct predictions:",
    int(df["correct"].sum())
)

print(
    "Incorrect predictions:",
    int((~df["correct"]).sum())
)


# ----------------------------------------
# 6. Analyze false positives
# ----------------------------------------

false_positives = df[
    df["error_type"] == "false_positive"
]

print("\n========== FALSE POSITIVES ==========")

print("Count:", len(false_positives))

if len(false_positives) > 0:

    print(
        "Mean fake probability:",
        round(
            false_positives["fake_probability"].mean(),
            4
        )
    )


# ----------------------------------------
# 7. Analyze false negatives
# ----------------------------------------

false_negatives = df[
    df["error_type"] == "false_negative"
]

print("\n========== FALSE NEGATIVES ==========")

print("Count:", len(false_negatives))

if len(false_negatives) > 0:

    print(
        "Mean fake probability:",
        round(
            false_negatives["fake_probability"].mean(),
            4
        )
    )


# ----------------------------------------
# 8. High-confidence mistakes
# ----------------------------------------

high_confidence_errors = df[
    (~df["correct"]) &
    (df["confidence"] >= 0.80)
]

print("\n========== HIGH-CONFIDENCE ERRORS ==========")

print(
    "Errors with confidence >= 80%:",
    len(high_confidence_errors)
)


# ----------------------------------------
# 9. Save detailed report
# ----------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ----------------------------------------
# 10. Final summary
# ----------------------------------------

print("\n========== ERROR ANALYSIS SUMMARY ==========")

print("Total test images:", len(df))
print("False positives:", len(false_positives))
print("False negatives:", len(false_negatives))
print("High-confidence errors:", len(high_confidence_errors))

print("\nReport saved:", OUTPUT_PATH)
