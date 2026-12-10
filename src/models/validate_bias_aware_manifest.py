
from pathlib import Path

import pandas as pd


# ----------------------------------------
# 1. Paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

ORIGINAL_PATH = (
    ROOT / "data" / "manifests" / "image_metadata.csv"
)

BIAS_AWARE_PATH = (
    ROOT
    / "data"
    / "manifests"
    / "image_metadata_bias_aware.csv"
)

REPORT_PATH = (
    ROOT / "reports" / "bias_aware_manifest_validation.csv"
)


# ----------------------------------------
# 2. Load manifests
# ----------------------------------------

original = pd.read_csv(ORIGINAL_PATH)
enriched = pd.read_csv(BIAS_AWARE_PATH)

print("Original rows:", len(original))
print("Bias-aware rows:", len(enriched))


# ----------------------------------------
# 3. Row count validation
# ----------------------------------------

print("\n========== ROW COUNT CHECK ==========")

print("Same row count:", len(original) == len(enriched))


# ----------------------------------------
# 4. Class distribution validation
# ----------------------------------------

print("\n========== CLASS COUNTS ==========")

print("Original:")
print(original["label"].value_counts())

print("\nBias-aware:")
print(enriched["label"].value_counts())


# ----------------------------------------
# 5. Split distribution validation
# ----------------------------------------

print("\n========== SPLIT COUNTS ==========")

print("Original:")
print(pd.crosstab(original["split"], original["label"]))

print("\nBias-aware:")
print(pd.crosstab(enriched["split"], enriched["label"]))


# ----------------------------------------
# 6. Duplicate checks
# ----------------------------------------

print("\n========== DUPLICATE CHECKS ==========")

print(
    "Duplicate image IDs:",
    enriched["image_id"].duplicated().sum()
)

print(
    "Duplicate file paths:",
    enriched["file_path"].duplicated().sum()
)


# ----------------------------------------
# 7. Missing value checks
# ----------------------------------------

required_columns = [
    "image_id",
    "file_path",
    "label",
    "split",
    "width_actual",
    "height_actual",
    "aspect_ratio_actual",
    "pixel_count_actual",
    "is_square",
    "resolution_category"
]

print("\n========== MISSING VALUES ==========")

missing_values = enriched[required_columns].isnull().sum()

print(missing_values)


# ----------------------------------------
# 8. Original vs enriched consistency
# ----------------------------------------

print("\n========== CONSISTENCY CHECK ==========")

original_check = original[
    ["image_id", "label", "split", "file_path"]
].copy()

enriched_check = enriched[
    ["image_id", "label", "split", "file_path"]
].copy()

comparison = original_check.merge(
    enriched_check,
    on="image_id",
    how="outer",
    suffixes=("_original", "_enriched"),
    indicator=True
)

missing_from_enriched = (
    comparison["_merge"] != "both"
).sum()

label_mismatches = (
    comparison["label_original"]
    != comparison["label_enriched"]
).sum()

split_mismatches = (
    comparison["split_original"]
    != comparison["split_enriched"]
).sum()

path_mismatches = (
    comparison["file_path_original"]
    != comparison["file_path_enriched"]
).sum()

print("Missing or unmatched image IDs:", missing_from_enriched)
print("Label mismatches:", label_mismatches)
print("Split mismatches:", split_mismatches)
print("File path mismatches:", path_mismatches)


# ----------------------------------------
# 9. Build validation report
# ----------------------------------------

report = pd.DataFrame({
    "validation_check": [
        "Original row count",
        "Bias-aware row count",
        "Duplicate image IDs",
        "Duplicate file paths",
        "Missing image IDs",
        "Missing file paths",
        "Missing labels",
        "Missing splits",
        "Missing actual widths",
        "Missing actual heights",
        "Missing aspect ratios",
        "Missing pixel counts",
        "Missing square flags",
        "Missing resolution categories",
        "Unmatched image IDs",
        "Label mismatches",
        "Split mismatches",
        "File path mismatches"
    ],
    "result": [
        len(original),
        len(enriched),
        enriched["image_id"].duplicated().sum(),
        enriched["file_path"].duplicated().sum(),
        enriched["image_id"].isnull().sum(),
        enriched["file_path"].isnull().sum(),
        enriched["label"].isnull().sum(),
        enriched["split"].isnull().sum(),
        enriched["width_actual"].isnull().sum(),
        enriched["height_actual"].isnull().sum(),
        enriched["aspect_ratio_actual"].isnull().sum(),
        enriched["pixel_count_actual"].isnull().sum(),
        enriched["is_square"].isnull().sum(),
        enriched["resolution_category"].isnull().sum(),
        missing_from_enriched,
        label_mismatches,
        split_mismatches,
        path_mismatches
    ]
})


# ----------------------------------------
# 10. Save report
# ----------------------------------------

REPORT_PATH.parent.mkdir(exist_ok=True)

report.to_csv(REPORT_PATH, index=False)

print("\n========== VALIDATION REPORT ==========")
print(report.to_string(index=False))

print("\nValidation report saved:")
print(REPORT_PATH)
