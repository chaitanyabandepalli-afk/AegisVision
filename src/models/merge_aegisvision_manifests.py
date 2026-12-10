
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

ORIGINAL = ROOT / "data" / "manifests" / "visual_only_manifest_clean.csv"
TIGAS = ROOT / "data" / "manifests" / "tigas_clean_manifest.csv"

OUTPUT = ROOT / "data" / "manifests" / "aegisvision_combined_manifest.csv"

# -----------------------------------
# Load original AegisVision manifest
# -----------------------------------

original = pd.read_csv(ORIGINAL)

print("Original manifest columns:", original.columns.tolist())

# Normalize labels into numeric convention:
# 0 = real, 1 = fake

def normalize_label(value):
    value = str(value).strip().lower()

    if value in ["0", "real", "true", "authentic"]:
        return 0

    if value in ["1", "fake", "ai", "generated", "synthetic"]:
        return 1

    raise ValueError(f"Unrecognized label: {value}")

original["label"] = original["label"].apply(normalize_label)

original_clean = pd.DataFrame({
    "image_id": original["image_id"].astype(str),
    "dataset_source": "AegisVision_Original",
    "source_path": original["file_path"].astype(str),
    "file_path": original["file_path"].astype(str),
    "label": original["label"],
    "split": original["split"].astype(str),
    "sha256": ""
})

# -----------------------------------
# Load cleaned TIGAS manifest
# -----------------------------------

tigas = pd.read_csv(TIGAS)

tigas_clean = pd.DataFrame({
    "image_id": tigas["image_id"].astype(str),
    "dataset_source": "TIGAS",
    "source_path": tigas["source_path"].astype(str),
    "file_path": tigas["file_path"].astype(str),
    "label": tigas["label"].astype(int),
    "split": "train",
    "sha256": tigas["sha256"].astype(str)
})

# -----------------------------------
# Combine
# -----------------------------------

combined = pd.concat(
    [original_clean, tigas_clean],
    ignore_index=True
)

# -----------------------------------
# Validation
# -----------------------------------

print("\n===== COMBINED MANIFEST CHECK =====")
print("Original images:", len(original_clean))
print("TIGAS images:", len(tigas_clean))
print("Combined rows:", len(combined))
print("Unique image IDs:", combined["image_id"].nunique())
print("Label counts:")
print(combined["label"].value_counts())
print("\nSource counts:")
print(combined["dataset_source"].value_counts())
print("\nSplit counts:")
print(combined.groupby(["dataset_source", "split"]).size())

if combined["image_id"].nunique() != len(combined):
    raise ValueError("Duplicate image IDs detected")

if not combined["label"].isin([0, 1]).all():
    raise ValueError("Unexpected labels")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
combined.to_csv(OUTPUT, index=False)

print("\nSaved combined manifest:")
print(OUTPUT)
