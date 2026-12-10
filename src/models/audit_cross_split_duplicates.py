
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

manifest_path = (
    ROOT / "data" / "manifests" /
    "aegisvision_combined_manifest.csv"
)

df = pd.read_csv(manifest_path)

print("\n========== HASH QUALITY ==========")
print("Missing hashes:", df["sha256"].isna().sum())
print("Unique hashes:", df["sha256"].nunique())

print("\n========== HASHES ACROSS SPLITS ==========")

hash_split_counts = (
    df.dropna(subset=["sha256"])
      .groupby("sha256")["split"]
      .nunique()
)

overlapping_hashes = hash_split_counts[hash_split_counts > 1]

print("Hashes occurring in multiple splits:", len(overlapping_hashes))

if len(overlapping_hashes) > 0:
    print("\nExamples:")
    print(overlapping_hashes.head(10))

print("\n========== IMAGE ID OVERLAP ==========")

id_split_counts = df.groupby("image_id")["split"].nunique()

print(
    "Image IDs appearing in multiple splits:",
    (id_split_counts > 1).sum()
)

print("\nCross-split duplicate audit completed.")
