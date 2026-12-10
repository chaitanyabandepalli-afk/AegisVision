
from pathlib import Path
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data" / "manifests" / "aegisvision_combined_manifest.csv"
AUDIT = ROOT / "reports" / "combined_dataset_path_audit.csv"
OUTPUT = ROOT / "reports" / "file_resolution_bias_analysis.csv"

manifest = pd.read_csv(MANIFEST)
audit = pd.read_csv(AUDIT)

# Merge using unique image_id only
df = manifest.merge(
    audit[["image_id", "sha256"]],
    on="image_id",
    how="inner"
)

print("Matched manifest rows:", len(df))

rows = []

print("\nAnalyzing file sizes and image dimensions...")

for _, row in df.iterrows():

    path = ROOT / str(row["file_path"])

    if not path.is_file():
        continue

    try:
        with Image.open(path) as img:
            width, height = img.size

        file_size = path.stat().st_size

        rows.append({
            "image_id": row["image_id"],
            "dataset_source": row["dataset_source"],
            "label": int(row["label"]),
            "width": width,
            "height": height,
            "pixel_count": width * height,
            "aspect_ratio": width / height,
            "file_size_bytes": file_size,
            "file_size_kb": file_size / 1024
        })

    except Exception as error:
        print("Skipping unreadable image:", path)
        print(error)

data = pd.DataFrame(rows)

if data.empty:
    raise ValueError("No valid images were analyzed. Check image paths.")

print("\n===== SOURCE AND LABEL COUNTS =====")
print(pd.crosstab(data["dataset_source"], data["label"]))

print("\n===== FILE SIZE BY SOURCE AND LABEL =====")
print(
    data.groupby(["dataset_source", "label"])["file_size_kb"]
    .agg(["count", "mean", "median", "std", "min", "max"])
    .round(2)
)

print("\n===== RESOLUTION BY SOURCE AND LABEL =====")
print(
    data.groupby(["dataset_source", "label"])["pixel_count"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(0)
)

print("\n===== WIDTH AND HEIGHT BY SOURCE AND LABEL =====")
print(
    data.groupby(["dataset_source", "label"])[["width", "height"]]
    .median()
    .round(0)
)

print("\n===== FILE SIZE LABEL DIFFERENCE WITHIN EACH SOURCE =====")

for source in data["dataset_source"].unique():

    subset = data[data["dataset_source"] == source]

    real_median = subset.loc[
        subset["label"] == 0, "file_size_kb"
    ].median()

    fake_median = subset.loc[
        subset["label"] == 1, "file_size_kb"
    ].median()

    print(f"\n{source}")
    print("Real median KB:", round(real_median, 2))
    print("Fake median KB:", round(fake_median, 2))

    if real_median > 0:
        print(
            "Fake / Real median ratio:",
            round(fake_median / real_median, 3)
        )

data.to_csv(OUTPUT, index=False)

print("\nAnalyzed images:", len(data))
print("\nDetailed report saved to:")
print(OUTPUT)
