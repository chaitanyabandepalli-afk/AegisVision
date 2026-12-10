
from pathlib import Path
import pandas as pd
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    ROOT / "data" / "manifests" /
    "aegisvision_group_experiment_manifest.csv"
)

REPORTS_DIR = ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

df = pd.read_csv(MANIFEST_PATH)

df = df[df["experiment_split"].isin(
    ["train", "validation", "test"]
)].copy()

# Resolve image paths
def resolve_path(path):
    p = Path(str(path))
    if p.is_absolute():
        return p
    return ROOT / p

df["resolved_path"] = df["file_path"].apply(resolve_path)

records = []

print("Auditing image preprocessing characteristics...")
print("Images:", len(df))

for _, row in df.iterrows():
    path = row["resolved_path"]

    try:
        with Image.open(path) as img:
            width, height = img.size
            original_mode = img.mode
            image_format = img.format

            records.append({
                "image_id": row["image_id"],
                "label": int(row["label"]),
                "experiment_split": row["experiment_split"],
                "generator_group": row["generator_group"],
                "width": width,
                "height": height,
                "aspect_ratio": width / height,
                "pixel_count": width * height,
                "is_square": int(width == height),
                "original_mode": original_mode,
                "image_format": image_format,
                "file_size_kb": path.stat().st_size / 1024
            })

    except Exception as e:
        print("FAILED:", row["image_id"], str(e))

audit = pd.DataFrame(records)

print("\nSuccessfully audited:", len(audit))

# --------------------------------------------------
# 1. Label-wise preprocessing properties
# --------------------------------------------------
print("\n========== LABEL-WISE PROPERTIES ==========")

label_summary = audit.groupby("label").agg(
    count=("image_id", "count"),
    mean_width=("width", "mean"),
    mean_height=("height", "mean"),
    mean_aspect_ratio=("aspect_ratio", "mean"),
    mean_pixel_count=("pixel_count", "mean"),
    square_rate=("is_square", "mean"),
    mean_file_size_kb=("file_size_kb", "mean")
)

print(label_summary.to_string())

# --------------------------------------------------
# 2. Split-wise label and square rates
# --------------------------------------------------
print("\n========== SPLIT / LABEL SQUARE RATE ==========")

square_summary = audit.groupby(
    ["experiment_split", "label"]
).agg(
    count=("image_id", "count"),
    square_rate=("is_square", "mean"),
    mean_aspect_ratio=("aspect_ratio", "mean"),
    mean_file_size_kb=("file_size_kb", "mean")
).reset_index()

print(square_summary.to_string(index=False))

# --------------------------------------------------
# 3. Image formats by label
# --------------------------------------------------
print("\n========== FORMAT BY LABEL ==========")

format_table = pd.crosstab(
    audit["label"],
    audit["image_format"],
    normalize="index"
)

print(format_table.to_string())

# --------------------------------------------------
# 4. Color modes by label
# --------------------------------------------------
print("\n========== COLOR MODE BY LABEL ==========")

mode_table = pd.crosstab(
    audit["label"],
    audit["original_mode"],
    normalize="index"
)

print(mode_table.to_string())

# --------------------------------------------------
# 5. Generator group × label counts
# --------------------------------------------------
print("\n========== GROUP / LABEL COUNTS ==========")

group_counts = pd.crosstab(
    audit["generator_group"],
    audit["label"]
)

print(group_counts.to_string())

# --------------------------------------------------
# 6. Save reports
# --------------------------------------------------
audit.to_csv(
    REPORTS_DIR / "task2i_preprocessing_image_audit.csv",
    index=False
)

label_summary.to_csv(
    REPORTS_DIR / "task2i_label_property_summary.csv"
)

square_summary.to_csv(
    REPORTS_DIR / "task2i_split_square_summary.csv",
    index=False
)

format_table.to_csv(
    REPORTS_DIR / "task2i_format_distribution.csv"
)

mode_table.to_csv(
    REPORTS_DIR / "task2i_color_mode_distribution.csv"
)

group_counts.to_csv(
    REPORTS_DIR / "task2i_group_label_counts.csv"
)

print("\n==========================================")
print("TASK 2I AUDIT COMPLETED")
print("Images audited:", len(audit))
print("Reports saved in:", REPORTS_DIR)
print("==========================================")
