
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

manifest_path = (
    ROOT / "data" / "manifests"
    / "aegisvision_group_experiment_manifest.csv"
)

df = pd.read_csv(manifest_path)

experiment = df[df["experiment_split"].isin(
    ["train", "validation", "test"]
)].copy()

print("\n========== TOTAL DATASET ==========")
print("Manifest rows:", len(df))
print("Experimental images:", len(experiment))
print("Excluded original images:", 
      (df["experiment_split"] == "excluded_original_legacy").sum())

print("\n========== SPLIT COUNTS ==========")
print(experiment["experiment_split"].value_counts())

print("\n========== LABEL DISTRIBUTION ==========")
print(pd.crosstab(
    experiment["experiment_split"],
    experiment["label"]
))

print("\n========== SOURCE CHECK ==========")
print(experiment["dataset_source"].value_counts())

print("\n========== MISSING HASHES ==========")
print(experiment["sha256"].isna().sum())

print("\n========== GROUP OVERLAP ==========")

split_groups = {
    split: set(experiment.loc[
        experiment["experiment_split"] == split,
        "generator_group"
    ])
    for split in ["train", "validation", "test"]
}

print("Train/validation:", 
      split_groups["train"] & split_groups["validation"])

print("Train/test:", 
      split_groups["train"] & split_groups["test"])

print("Validation/test:", 
      split_groups["validation"] & split_groups["test"])

print("\n========== HASH OVERLAP ==========")

hash_splits = experiment.groupby("sha256")[
    "experiment_split"
].nunique()

print("Hashes across multiple splits:",
      (hash_splits > 1).sum())

print("\n========== FILE EXISTENCE ==========")

missing_files = 0

for path in experiment["file_path"]:
    file_path = Path(str(path))

    if not file_path.is_absolute():
        file_path = ROOT / file_path

    if not file_path.exists():
        missing_files += 1

print("Missing image files:", missing_files)

print("\nValidation completed.")
