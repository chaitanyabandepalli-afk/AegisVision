
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

manifest_path = (
    ROOT / "data" / "manifests" /
    "aegisvision_combined_manifest.csv"
)

df = pd.read_csv(manifest_path)

print("\n========== MANIFEST COLUMNS ==========")
print(df.columns.tolist())

print("\n========== SPLIT DISTRIBUTION ==========")

if "split" in df.columns:
    print(df["split"].value_counts(dropna=False))

    print("\n========== SOURCE BY SPLIT ==========")
    print(pd.crosstab(df["dataset_source"], df["split"]))

    print("\n========== LABEL BY SPLIT ==========")
    print(pd.crosstab(df["label"], df["split"]))
else:
    print("No split column exists.")

print("\n========== SOURCE / LABEL / SPLIT ==========")

if "split" in df.columns:
    print(
        df.groupby(
            ["dataset_source", "split", "label"],
            dropna=False
        ).size()
    )

print("\nSplit inspection completed.")
