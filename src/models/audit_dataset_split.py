
import pandas as pd
from pathlib import Path

# Load dataset metadata
manifest_path = Path("data/manifests/image_metadata.csv")
df = pd.read_csv(manifest_path)

print("\n========== DATASET SPLIT AUDIT ==========\n")

# 1. Count images in each split
print("Images per split:")
print(df["split"].value_counts())

# 2. Check class distribution per split
print("\nClass distribution per split:")
print(pd.crosstab(df["split"], df["label"]))

# 3. Check whether file paths appear more than once
duplicate_paths = df[df["file_path"].duplicated(keep=False)]

print("\nDuplicate file paths:", len(duplicate_paths))

# 4. Check missing split values
print("Missing split values:", df["split"].isna().sum())

# 5. Check missing labels
print("Missing labels:", df["label"].isna().sum())

# 6. Check whether the same path exists across different splits
path_split_counts = df.groupby("file_path")["split"].nunique()
cross_split_paths = path_split_counts[path_split_counts > 1]

print("Paths appearing across multiple splits:", len(cross_split_paths))

# 7. Save audit report
report_path = Path("reports/dataset_split_audit.csv")
report_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(report_path, index=False)

print("\nAudit saved to:", report_path)
