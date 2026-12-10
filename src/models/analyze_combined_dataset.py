
from pathlib import Path
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data" / "manifests" / "aegisvision_combined_manifest.csv"
AUDIT = ROOT / "reports" / "combined_dataset_path_audit.csv"

OUTPUT = ROOT / "reports" / "combined_dataset_composition.csv"

df = pd.read_csv(MANIFEST)
audit = pd.read_csv(AUDIT)

df = df.merge(
    audit[["image_id", "readable"]],
    on="image_id",
    how="left"
)

df = df[df["readable"] == True].copy()

widths = []
heights = []

print("Analyzing image dimensions...")

for path in df["file_path"]:
    full_path = ROOT / str(path)

    with Image.open(full_path) as img:
        width, height = img.size

    widths.append(width)
    heights.append(height)

df["width"] = widths
df["height"] = heights
df["aspect_ratio"] = df["width"] / df["height"]
df["resolution"] = df["width"] * df["height"]

print("\n===== DATASET SOURCE DISTRIBUTION =====")
print(df["dataset_source"].value_counts())

print("\n===== REAL / FAKE DISTRIBUTION BY SOURCE =====")
print(
    pd.crosstab(
        df["dataset_source"],
        df["label"],
        margins=True
    )
)

print("\n===== IMAGE DIMENSION SUMMARY =====")
print(
    df.groupby("dataset_source")[
        ["width", "height", "aspect_ratio", "resolution"]
    ].describe().round(3)
)

print("\n===== LABEL-WISE ASPECT RATIO SUMMARY =====")
print(
    df.groupby(["dataset_source", "label"])["aspect_ratio"]
    .describe()
    .round(3)
)

print("\n===== SQUARE IMAGE PERCENTAGES =====")
df["is_square"] = df["width"] == df["height"]

print(
    pd.crosstab(
        [df["dataset_source"], df["label"]],
        df["is_square"],
        normalize="index"
    ).round(3) * 100
)

df.to_csv(OUTPUT, index=False)

print("\nDetailed composition report saved to:")
print(OUTPUT)
