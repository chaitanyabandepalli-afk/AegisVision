
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "reports" / "tigas_full_validation.csv"

OUTPUT = ROOT / "data" / "manifests" / "tigas_clean_manifest.csv"

df = pd.read_csv(INPUT)

# Keep only valid images
df = df[df["valid_image"] == True].copy()

# Remove exact duplicates, keeping the first occurrence
before = len(df)

df = df.drop_duplicates(
    subset="sha256",
    keep="first"
).copy()

removed = before - len(df)

# Build clean manifest with source information
clean = pd.DataFrame({
    "image_id": [
        f"TIGAS_{i:05d}" for i in range(len(df))
    ],
    "dataset_source": "TIGAS",
    "source_path": df["source_path"].values,
    "file_path": df["local_path"].values,
    "label": df["label"].values,
    "width": df["width"].values,
    "height": df["height"].values,
    "sha256": df["sha256"].values
})

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

clean.to_csv(OUTPUT, index=False)

print("\n===== CLEAN TIGAS MANIFEST =====")
print("Before deduplication:", before)
print("Duplicates removed:", removed)
print("Unique valid images:", len(clean))

print("\nLabel distribution:")
print(clean["label"].value_counts())

print("\nUnique source paths:", clean["source_path"].nunique())
print("\nSaved to:")
print(OUTPUT)
