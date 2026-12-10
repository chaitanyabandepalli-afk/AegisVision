
from pathlib import Path
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

manifest_path = (
    ROOT / "data" / "manifests"
    / "aegisvision_group_experiment_manifest.csv"
)

report_path = (
    ROOT / "reports"
    / "group_experiment_image_dimensions.csv"
)

df = pd.read_csv(manifest_path)

experiment = df[
    df["experiment_split"].isin(
        ["train", "validation", "test"]
    )
].copy()

records = []

print("Analyzing image dimensions and formats...")

for _, row in experiment.iterrows():
    path = Path(str(row["file_path"]))

    if not path.is_absolute():
        path = ROOT / path

    try:
        with Image.open(path) as image:
            width, height = image.size
            image_format = image.format

        records.append({
            "image_id": row["image_id"],
            "experiment_split": row["experiment_split"],
            "label": row["label"],
            "generator_group": row["generator_group"],
            "width": width,
            "height": height,
            "pixel_count": width * height,
            "aspect_ratio": round(width / height, 4),
            "is_square": width == height,
            "format": image_format
        })

    except Exception as error:
        print("Failed:", path, error)

audit = pd.DataFrame(records)

report_path.parent.mkdir(parents=True, exist_ok=True)
audit.to_csv(report_path, index=False)

print("\n========== AUDIT SUMMARY ==========")
print("Images analyzed:", len(audit))
print("Missing dimension records:", 4999 - len(audit))

print("\n========== SPLIT COUNTS ==========")
print(audit["experiment_split"].value_counts())

print("\n========== CLASS DIMENSION SUMMARY ==========")
print(
    audit.groupby(["experiment_split", "label"])[
        ["width", "height", "pixel_count", "aspect_ratio"]
    ].mean().round(3)
)

print("\n========== SQUARE IMAGE PERCENTAGE ==========")
print(
    audit.groupby(["experiment_split", "label"])[
        "is_square"
    ].mean().mul(100).round(2)
)

print("\n========== IMAGE FORMAT DISTRIBUTION ==========")
print(
    pd.crosstab(
        audit["experiment_split"],
        audit["format"]
    )
)

print("\n========== LABEL BY FORMAT ==========")
print(
    pd.crosstab(
        audit["label"],
        audit["format"]
    )
)

print("\nReport saved to:")
print(report_path)
