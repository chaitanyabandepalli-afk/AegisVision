
from pathlib import Path
import pandas as pd

# --------------------------------
# 1. Paths
# --------------------------------

project_root = Path(__file__).resolve().parents[2]

input_csv = project_root / "data" / "raw" / "tigas" / "annotations01.csv"

output_csv = project_root / "data" / "manifests" / "tigas_selected_5000.csv"

# --------------------------------
# 2. Read annotation CSV
# --------------------------------

df = pd.read_csv(input_csv)

print("Original rows:", len(df))
print("Original columns:", df.columns.tolist())

# --------------------------------
# 3. Clean and validate
# --------------------------------

df = df.dropna(subset=["image_path", "label"])

df["label"] = pd.to_numeric(df["label"], errors="coerce")
df = df.dropna(subset=["label"])

df["label"] = df["label"].astype(int)

# Keep only expected labels
df = df[df["label"].isin([0, 1])]

# Remove duplicate paths
df = df.drop_duplicates(subset=["image_path"])

# --------------------------------
# 4. Select balanced subset
# --------------------------------

real_images = df[df["label"] == 0]
fake_images = df[df["label"] == 1]

print("Available real:", len(real_images))
print("Available fake:", len(fake_images))

sample_size = 2500

if len(real_images) < sample_size or len(fake_images) < sample_size:
    raise ValueError("Not enough images for requested balanced sample.")

selected_real = real_images.sample(
    n=sample_size,
    random_state=42
)

selected_fake = fake_images.sample(
    n=sample_size,
    random_state=42
)

selected = pd.concat(
    [selected_real, selected_fake],
    ignore_index=True
)

# Shuffle selected rows
selected = selected.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)

# --------------------------------
# 5. Save manifest
# --------------------------------

output_csv.parent.mkdir(parents=True, exist_ok=True)

selected.to_csv(output_csv, index=False)

print("\nSelection completed!")
print("Selected rows:", len(selected))
print("Label counts:")
print(selected["label"].value_counts())

print("\nSaved manifest to:")
print(output_csv)
