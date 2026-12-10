
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

manifest_path = (
    ROOT / "data" / "manifests"
    / "aegisvision_combined_hashed_manifest.csv"
)

df = pd.read_csv(manifest_path)

# Use TIGAS only for this group-held-out experiment
tigas = df[df["dataset_source"] == "TIGAS"].copy()

# Extract the group name from:
# images/ADM/0_real/image.png
tigas["group"] = tigas["source_path"].apply(
    lambda path: Path(str(path)).parts[-3]
)

groups = sorted(tigas["group"].unique())

# Reproducible random allocation
rng = np.random.default_rng(42)
rng.shuffle(groups)

test_groups = groups[:4]
validation_groups = groups[4:8]
train_groups = groups[8:]

print("\n========== GROUP ALLOCATION ==========")
print("Total groups:", len(groups))
print("Train groups:", len(train_groups))
print("Validation groups:", len(validation_groups))
print("Test groups:", len(test_groups))

print("\nTrain:", sorted(train_groups))
print("Validation:", sorted(validation_groups))
print("Test:", sorted(test_groups))

# Preview image counts and labels per proposed split
allocation = {
    "train": train_groups,
    "validation": validation_groups,
    "test": test_groups
}

print("\n========== PROPOSED IMAGE DISTRIBUTION ==========")

for split_name, split_groups in allocation.items():
    subset = tigas[tigas["group"].isin(split_groups)]

    print(f"\n{split_name.upper()}")
    print("Images:", len(subset))
    print("Real (label 0):", (subset["label"] == 0).sum())
    print("Fake (label 1):", (subset["label"] == 1).sum())
    print("Fake percentage:",
          round((subset["label"] == 1).mean() * 100, 2))

print("\n========== GROUP LEAKAGE CHECK ==========")

print("Train/validation overlap:",
      set(train_groups) & set(validation_groups))

print("Train/test overlap:",
      set(train_groups) & set(test_groups))

print("Validation/test overlap:",
      set(validation_groups) & set(test_groups))

print("\nPlanner finished. No files were modified.")
