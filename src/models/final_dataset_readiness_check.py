
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

required_files = [
    "data/manifests/aegisvision_combined_manifest.csv",
    "data/manifests/tigas_clean_manifest.csv",
    "reports/combined_dataset_path_audit.csv",
    "reports/file_resolution_bias_analysis.csv",
    "reports/metadata_only_baseline_metrics.csv",
    "reports/source_wise_metadata_audit.csv",
    "reports/combined_dataset_bias_report.md",
    "reports/metadata_bias_plots/aspect_ratio_bias.png",
    "reports/metadata_bias_plots/file_size_mb_bias.png",
    "reports/metadata_bias_plots/resolution_megapixels_bias.png",
    "reports/metadata_bias_plots/width_bias.png",
    "reports/metadata_bias_plots/height_bias.png",
]

print("\n========== AEGISVISION READINESS CHECK ==========\n")

missing = []

for relative_path in required_files:
    path = ROOT / relative_path

    if path.exists():
        print(f"[FOUND]   {relative_path}")
    else:
        print(f"[MISSING] {relative_path}")
        missing.append(relative_path)

manifest_path = ROOT / "data/manifests/aegisvision_combined_manifest.csv"

if manifest_path.exists():
    df = pd.read_csv(manifest_path)

    print("\n========== MANIFEST SUMMARY ==========")
    print("Total images:", len(df))
    print("\nClass distribution:")
    print(df["label"].value_counts().sort_index())

    print("\nSource distribution:")
    print(df["dataset_source"].value_counts())

    print("\nUnique image IDs:", df["image_id"].nunique())
    print("Duplicate image IDs:", df["image_id"].duplicated().sum())

print("\n========== FINAL STATUS ==========")

if not missing:
    print("All expected Step 1-19 artifacts were found.")
else:
    print("Some expected artifacts are missing.")
    print("Review the missing files listed above.")

print("\nDataset audit workflow verification completed.")
