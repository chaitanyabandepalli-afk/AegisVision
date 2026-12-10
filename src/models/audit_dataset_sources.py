
import pandas as pd
from pathlib import Path

manifest_path = Path("data/manifests/image_metadata.csv")
df = pd.read_csv(manifest_path)

print("\n========== DATASET SOURCE AUDIT ==========\n")

print("Available metadata columns:")
print(df.columns.tolist())

# Look for likely source/provenance fields
possible_source_columns = [
    column for column in df.columns
    if any(word in column.lower() for word in
           ["source", "dataset", "generator", "origin", "website", "url"])
]

if not possible_source_columns:
    print("\nNo explicit source/provenance columns found.")
    print("We cannot reliably identify original image sources from this manifest.")
else:
    print("\nPotential source columns:", possible_source_columns)

    for column in possible_source_columns:
        print(f"\nDistribution for '{column}':")
        print(pd.crosstab(df["label"], df[column], dropna=False))

        print(f"\nSource distribution across splits for '{column}':")
        print(pd.crosstab(df["split"], df[column], dropna=False))

# Check whether filename patterns might indicate different origins
df["filename_prefix"] = (
    df["file_path"]
    .apply(lambda path: Path(path).stem.split("_")[0])
)

print("\nFilename prefix distribution by label:")
print(pd.crosstab(df["label"], df["filename_prefix"]))

report_path = Path("reports/dataset_source_audit.csv")
report_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(report_path, index=False)

print("\nAudit saved to:", report_path)
