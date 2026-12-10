
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

manifest_path = (
    ROOT / "data" / "manifests"
    / "aegisvision_combined_hashed_manifest.csv"
)

df = pd.read_csv(manifest_path)

tigas = df[df["dataset_source"] == "TIGAS"].copy()


def extract_group(source_path):
    parts = Path(str(source_path)).parts

    # Example:
    # images/SDXL/1_fake/image.png
    # Group = SDXL
    if len(parts) >= 4:
        return parts[-3]

    return "unknown"


tigas["generator_group"] = tigas["source_path"].apply(
    extract_group
)

print("\n========== NUMBER OF TIGAS GROUPS ==========")
print("Unique groups:", tigas["generator_group"].nunique())

print("\n========== GROUP IMAGE COUNTS ==========")
print(
    tigas["generator_group"]
    .value_counts()
    .sort_values(ascending=False)
)

print("\n========== GROUP BY LABEL ==========")
group_label_counts = pd.crosstab(
    tigas["generator_group"],
    tigas["label"]
)

group_label_counts.columns = ["real_label_0", "fake_label_1"]

print(group_label_counts)

print("\n========== GROUP BY SPLIT ==========")
print(
    pd.crosstab(
        tigas["generator_group"],
        tigas["split"]
    )
)

print("\n========== GROUP CLASS BALANCE ==========")
group_label_counts["total"] = group_label_counts.sum(axis=1)

group_label_counts["fake_percentage"] = (
    group_label_counts["fake_label_1"]
    / group_label_counts["total"] * 100
).round(2)

print(
    group_label_counts.sort_values(
        "total", ascending=False
    )
)

print("\nTIGAS group analysis completed.")
