
import pandas as pd
from PIL import Image
from pathlib import Path

manifest = pd.read_csv("data/manifests/image_metadata.csv")

results = []

print("Inspecting image dimensions and file sizes...")

for _, row in manifest.iterrows():
    image_path = Path(row["file_path"])

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        file_size_kb = image_path.stat().st_size / 1024

        results.append({
            "file_path": str(image_path),
            "label": row["label"],
            "split": row["split"],
            "width": width,
            "height": height,
            "aspect_ratio": round(width / height, 4),
            "file_size_kb": round(file_size_kb, 2),
            "pixel_count": width * height
        })

    except Exception as error:
        print("Could not inspect:", image_path, error)

quality_df = pd.DataFrame(results)

print("\n========== IMAGE QUALITY AUDIT ==========")

print("\nImages successfully inspected:", len(quality_df))

print("\nDimension distribution by label:")
print(
    quality_df.groupby("label")[["width", "height"]]
    .describe()
    .round(2)
)

print("\nAspect ratio statistics by label:")
print(
    quality_df.groupby("label")["aspect_ratio"]
    .describe()
    .round(3)
)

print("\nFile size statistics by label (KB):")
print(
    quality_df.groupby("label")["file_size_kb"]
    .describe()
    .round(2)
)

print("\nResolution statistics by label:")
print(
    quality_df.groupby("label")["pixel_count"]
    .describe()
    .round(0)
)

report_path = Path("reports/image_quality_audit.csv")
report_path.parent.mkdir(parents=True, exist_ok=True)

quality_df.to_csv(report_path, index=False)

print("\nAudit saved to:", report_path)
