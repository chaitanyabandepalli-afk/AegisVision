
from pathlib import Path
from collections import Counter

import pandas as pd
from PIL import Image


# ----------------------------------------
# 1. Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = ROOT / "data" / "manifests" / "image_metadata.csv"
REPORTS_DIR = ROOT / "reports"

OUTPUT_PATH = REPORTS_DIR / "dimension_overlap_analysis.csv"

REPORTS_DIR.mkdir(exist_ok=True)


# ----------------------------------------
# 2. Load manifest
# ----------------------------------------

df = pd.read_csv(MANIFEST_PATH)

print("Images in manifest:", len(df))


# ----------------------------------------
# 3. Extract actual image dimensions
# ----------------------------------------

records = []
failed_images = 0

for _, row in df.iterrows():

    image_path = Path(str(row["file_path"]))

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        records.append({
            "image_id": row["image_id"],
            "file_path": row["file_path"],
            "label": row["label"],
            "split": row["split"],
            "width": width,
            "height": height,
            "aspect_ratio": round(width / height, 4),
            "pixel_count": width * height
        })

    except Exception as error:
        failed_images += 1
        print("Could not read:", image_path)


# ----------------------------------------
# 4. Create analysis dataframe
# ----------------------------------------

data = pd.DataFrame(records)

print("\nSuccessfully analyzed:", len(data))
print("Failed images:", failed_images)


# ----------------------------------------
# 5. Dimension statistics by class
# ----------------------------------------

print("\n========== DIMENSION STATISTICS ==========")

statistics = data.groupby("label")[
    ["width", "height", "aspect_ratio", "pixel_count"]
].describe()

print(statistics)


# ----------------------------------------
# 6. Exact dimension overlap
# ----------------------------------------

fake_dimensions = set(
    zip(
        data.loc[data["label"] == "fake", "width"],
        data.loc[data["label"] == "fake", "height"]
    )
)

real_dimensions = set(
    zip(
        data.loc[data["label"] == "real", "width"],
        data.loc[data["label"] == "real", "height"]
    )
)

shared_dimensions = fake_dimensions.intersection(real_dimensions)

print("\n========== EXACT DIMENSION OVERLAP ==========")

print("Unique fake dimension pairs:", len(fake_dimensions))
print("Unique real dimension pairs:", len(real_dimensions))
print("Shared dimension pairs:", len(shared_dimensions))

if shared_dimensions:
    print("\nShared width-height pairs:")
    for dimensions in sorted(shared_dimensions):
        print(dimensions)
else:
    print("No exact width-height pairs shared by both classes.")


# ----------------------------------------
# 7. Square vs non-square distribution
# ----------------------------------------

data["shape_type"] = data.apply(
    lambda row: "square"
    if row["width"] == row["height"]
    else "non_square",
    axis=1
)

shape_distribution = pd.crosstab(
    data["label"],
    data["shape_type"]
)

print("\n========== SHAPE DISTRIBUTION ==========")
print(shape_distribution)


# ----------------------------------------
# 8. Dimension range overlap
# ----------------------------------------

print("\n========== DIMENSION RANGE OVERLAP ==========")

for feature in ["width", "height", "pixel_count"]:

    fake_values = data.loc[
        data["label"] == "fake", feature
    ]

    real_values = data.loc[
        data["label"] == "real", feature
    ]

    lower_overlap = max(fake_values.min(), real_values.min())
    upper_overlap = min(fake_values.max(), real_values.max())

    print(f"\nFeature: {feature}")

    if lower_overlap <= upper_overlap:
        print(
            "Overlapping numeric range:",
            lower_overlap,
            "to",
            upper_overlap
        )
    else:
        print("No overlapping numeric range.")


# ----------------------------------------
# 9. Save detailed report
# ----------------------------------------

data.to_csv(OUTPUT_PATH, index=False)

print("\nDetailed analysis saved to:")
print(OUTPUT_PATH)
