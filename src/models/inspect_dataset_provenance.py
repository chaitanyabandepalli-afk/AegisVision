from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

manifest_path = (
    ROOT / "data" / "manifests"
    / "aegisvision_combined_hashed_manifest.csv"
)

df = pd.read_csv(manifest_path)

print("\n========== DATASET SOURCES ==========")
print(df["dataset_source"].value_counts())

print("\n========== SOURCE AND LABEL ==========")
print(pd.crosstab(df["dataset_source"], df["label"]))

print("\n========== SOURCE PATH EXAMPLES ==========")
for source in df["dataset_source"].unique():
    print(f"\n--- {source} ---")
    examples = df.loc[
        df["dataset_source"] == source, "source_path"
    ].head(10)

    for path in examples:
        print(path)

print("\n========== SOURCE PATH PARENT GROUPS ==========")
df["source_parent"] = df["source_path"].astype(str).apply(
    lambda path: Path(path).parent.name
)

print(
    df.groupby(["dataset_source", "source_parent"])
    .size()
    .sort_values(ascending=False)
    .head(20)
)

print("\n========== FILE EXTENSIONS ==========")
df["extension"] = df["file_path"].astype(str).apply(
    lambda path: Path(path).suffix.lower()
)

print(pd.crosstab(df["dataset_source"], df["extension"]))

print("\nProvenance inspection completed.")