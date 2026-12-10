
from pathlib import Path

import pandas as pd
from PIL import Image


# ----------------------------------------
# 1. Paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = ROOT / "data" / "manifests" / "image_metadata.csv"

OUTPUT_PATH = (
    ROOT
    / "data"
    / "manifests"
    / "image_metadata_bias_aware.csv"
)

OUTPUT_PATH.parent.mkdir(exist_ok=True)


# ----------------------------------------
# 2. Load original manifest
# ----------------------------------------

df = pd.read_csv(MANIFEST_PATH)

print("Original images:", len(df))


# ----------------------------------------
# 3. Extract image properties
# ----------------------------------------

records = []
failed = 0

for _, row in df.iterrows():

    image_path = Path(str(row["file_path"]))

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        aspect_ratio = width / height
        pixel_count = width * height

        is_square = width == height

        if pixel_count < 128 * 128:
            resolution_category = "low"

        elif pixel_count < 512 * 512:
            resolution_category = "medium"

        else:
            resolution_category = "high"

        record = row.to_dict()

        record["width_actual"] = width
        record["height_actual"] = height
        record["aspect_ratio_actual"] = round(
            aspect_ratio, 4
        )
        record["pixel_count_actual"] = pixel_count
        record["is_square"] = is_square
        record["resolution_category"] = resolution_category

        # Eligibility is descriptive, not proof of fairness.
        record["square_subset_eligible"] = is_square

        records.append(record)

    except Exception as error:
        failed += 1
        print("Failed:", image_path, "|", error)


# ----------------------------------------
# 4. Create enriched manifest
# ----------------------------------------

bias_df = pd.DataFrame(records)

print("\nSuccessfully processed:", len(bias_df))
print("Failed images:", failed)


# ----------------------------------------
# 5. Distribution checks
# ----------------------------------------

print("\n========== CLASS DISTRIBUTION ==========")

print(bias_df["label"].value_counts())


print("\n========== SPLIT DISTRIBUTION ==========")

print(
    pd.crosstab(
        bias_df["split"],
        bias_df["label"]
    )
)


print("\n========== SQUARE DISTRIBUTION ==========")

print(
    pd.crosstab(
        bias_df["label"],
        bias_df["is_square"]
    )
)


print("\n========== RESOLUTION DISTRIBUTION ==========")

print(
    pd.crosstab(
        bias_df["label"],
        bias_df["resolution_category"]
    )
)


# ----------------------------------------
# 6. Verify required fields
# ----------------------------------------

required_columns = [
    "label",
    "split",
    "width_actual",
    "height_actual",
    "aspect_ratio_actual",
    "pixel_count_actual",
    "is_square",
    "resolution_category",
    "square_subset_eligible"
]

missing_columns = [
    column
    for column in required_columns
    if column not in bias_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ----------------------------------------
# 7. Save
# ----------------------------------------

bias_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nBias-aware manifest saved:")
print(OUTPUT_PATH)

print("\nNew columns:")
for column in required_columns:
    print("-", column)
