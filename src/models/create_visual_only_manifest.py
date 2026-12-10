
from pathlib import Path
import pandas as pd

# ----------------------------------------
# 1. Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

input_path = ROOT / "data" / "manifests" / "image_metadata_bias_aware.csv"

output_path = ROOT / "data" / "manifests" / "visual_only_manifest_clean.csv"

report_path = ROOT / "reports" / "visual_only_manifest_validation.csv"


# ----------------------------------------
# 2. Load the original bias-aware manifest
# ----------------------------------------

df = pd.read_csv(input_path)

print("Original manifest loaded:", len(df), "rows")


# ----------------------------------------
# 3. Keep only permitted columns
# ----------------------------------------

allowed_columns = [
    "image_id",
    "file_path",
    "label",
    "split"
]

missing_columns = [
    column for column in allowed_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Required columns are missing: {missing_columns}"
    )

visual_df = df[allowed_columns].copy()


# ----------------------------------------
# 4. Validate the clean manifest
# ----------------------------------------

checks = []

def add_check(name, result):
    checks.append({
        "check": name,
        "result": str(result),
        "passed": bool(result)
    })


add_check("Exactly 1000 images", len(visual_df) == 1000)

add_check(
    "Only permitted columns",
    list(visual_df.columns) == allowed_columns
)

add_check(
    "No missing values",
    not visual_df.isnull().any().any()
)

add_check(
    "Unique image IDs",
    visual_df["image_id"].is_unique
)

add_check(
    "Unique file paths",
    visual_df["file_path"].is_unique
)

add_check(
    "Balanced labels",
    visual_df["label"].value_counts().to_dict()
    == {"fake": 500, "real": 500}
)

add_check(
    "Expected split counts",
    visual_df["split"].value_counts().to_dict()
    == {"train": 700, "validation": 150, "test": 150}
)


# ----------------------------------------
# 5. Confirm metadata columns are excluded
# ----------------------------------------

excluded_columns = [
    "width",
    "height",
    "aspect_ratio_actual",
    "pixel_count_actual",
    "is_square",
    "resolution_category",
    "square_subset_eligible",
    "source",
    "generator",
    "file_size"
]

for column in excluded_columns:
    add_check(
        f"Excluded metadata: {column}",
        column not in visual_df.columns
    )


# ----------------------------------------
# 6. Save clean manifest and validation
# ----------------------------------------

output_path.parent.mkdir(parents=True, exist_ok=True)
report_path.parent.mkdir(parents=True, exist_ok=True)

visual_df.to_csv(output_path, index=False)

validation_df = pd.DataFrame(checks)
validation_df.to_csv(report_path, index=False)


# ----------------------------------------
# 7. Display results
# ----------------------------------------

print("\n========== CLEAN VISUAL-ONLY MANIFEST ==========")

print("Final columns:", visual_df.columns.tolist())
print("Total images:", len(visual_df))

print("\nLabel distribution:")
print(visual_df["label"].value_counts())

print("\nSplit distribution:")
print(visual_df["split"].value_counts())

print("\nValidation results:")
print(validation_df.to_string(index=False))

print("\nAll checks passed:", validation_df["passed"].all())

print("\nClean manifest saved to:")
print(output_path)

print("\nValidation report saved to:")
print(report_path)
