
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

input_path = (
    ROOT / "data" / "manifests"
    / "aegisvision_combined_hashed_manifest.csv"
)

output_path = (
    ROOT / "data" / "manifests"
    / "aegisvision_group_experiment_manifest.csv"
)

df = pd.read_csv(input_path)

train_groups = [
    "ADM", "DALLE2", "Glide", "Midjourney", "VQDM",
    "art001", "art002_3", "face", "sd14", "sd15_2", "sd_xl"
]

validation_groups = [
    "art002_1", "biggan", "gaugan", "wuk"
]

test_groups = [
    "art002_2", "art002_4", "sd15_1", "stargan"
]


def extract_group(source_path):
    parts = Path(str(source_path)).parts

    if len(parts) >= 4:
        return parts[-3]

    return "unknown"


df["generator_group"] = df["source_path"].apply(
    extract_group
)

# Existing images are excluded unless assigned to this experiment.
df["experiment_split"] = "excluded_original_legacy"

tigas_mask = df["dataset_source"] == "TIGAS"

df.loc[
    tigas_mask & df["generator_group"].isin(train_groups),
    "experiment_split"
] = "train"

df.loc[
    tigas_mask & df["generator_group"].isin(validation_groups),
    "experiment_split"
] = "validation"

df.loc[
    tigas_mask & df["generator_group"].isin(test_groups),
    "experiment_split"
] = "test"

df.to_csv(output_path, index=False)

print("\n========== EXPERIMENT MANIFEST ==========")
print("Total rows:", len(df))
print("Saved:", output_path)

print("\n========== EXPERIMENT SPLIT COUNTS ==========")
print(df["experiment_split"].value_counts())

print("\n========== LABEL DISTRIBUTION ==========")
print(
    pd.crosstab(
        df["experiment_split"],
        df["label"]
    )
)

print("\n========== GROUP LEAKAGE CHECK ==========")

experiment = df[df["dataset_source"] == "TIGAS"]

group_splits = experiment.groupby(
    "generator_group"
)["experiment_split"].nunique()

print(
    "Groups appearing in multiple splits:",
    (group_splits > 1).sum()
)

print("\n========== HASH CHECK ==========")
print(
    "Missing hashes:",
    df[df["dataset_source"] == "TIGAS"]["sha256"].isna().sum()
)

print("\nManifest creation completed.")
