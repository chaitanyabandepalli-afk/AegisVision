
from pathlib import Path

import pandas as pd
from PIL import Image


# ----------------------------------------
# 1. Paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = ROOT / "data" / "manifests" / "image_metadata.csv"

OUTPUT_DIR = ROOT / "data" / "manifests"
OUTPUT_PATH = OUTPUT_DIR / "square_balanced_exploratory.csv"

OUTPUT_DIR.mkdir(exist_ok=True)


# ----------------------------------------
# 2. Load manifest
# ----------------------------------------

df = pd.read_csv(MANIFEST_PATH)

records = []

print("Analyzing image dimensions...")


# ----------------------------------------
# 3. Identify square images
# ----------------------------------------

for _, row in df.iterrows():

    image_path = Path(str(row["file_path"]))

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        if width == height:

            record = row.to_dict()

            record["width_actual"] = width
            record["height_actual"] = height

            records.append(record)

    except Exception as error:
        print("Image read error:", image_path)


square_df = pd.DataFrame(records)

print("\n========== SQUARE IMAGE COUNTS ==========")

print(square_df["label"].value_counts())


# ----------------------------------------
# 4. Separate classes
# ----------------------------------------

fake_df = square_df[
    square_df["label"] == "fake"
].copy()

real_df = square_df[
    square_df["label"] == "real"
].copy()


# ----------------------------------------
# 5. Create exploratory balanced subset
# ----------------------------------------

if len(real_df) == 0 or len(fake_df) == 0:

    raise ValueError(
        "Both classes must contain square images."
    )


sample_count = min(len(fake_df), len(real_df))

fake_sample = fake_df.sample(
    n=sample_count,
    random_state=42
)

real_sample = real_df.sample(
    n=sample_count,
    random_state=42
)


subset = pd.concat(
    [fake_sample, real_sample],
    ignore_index=True
)

subset = subset.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


# ----------------------------------------
# 6. Verify class balance
# ----------------------------------------

print("\n========== BALANCED SUBSET ==========")

print("Total images:", len(subset))

print("\nClass counts:")
print(subset["label"].value_counts())

print("\nOriginal split counts:")
print(
    pd.crosstab(
        subset["split"],
        subset["label"]
    )
)


# ----------------------------------------
# 7. Check exact dimension overlap
# ----------------------------------------

fake_dims = set(
    zip(
        subset.loc[
            subset["label"] == "fake",
            "width_actual"
        ],
        subset.loc[
            subset["label"] == "fake",
            "height_actual"
        ]
    )
)

real_dims = set(
    zip(
        subset.loc[
            subset["label"] == "real",
            "width_actual"
        ],
        subset.loc[
            subset["label"] == "real",
            "height_actual"
        ]
    )
)

print("\nShared exact dimensions:", fake_dims & real_dims)


# ----------------------------------------
# 8. Save exploratory subset
# ----------------------------------------

subset.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nSubset saved to:")
print(OUTPUT_PATH)

print("\nWARNING:")
print(
    "This subset is class-balanced but not "
    "dimension-matched. It is exploratory only."
)
