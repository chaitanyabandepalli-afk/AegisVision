
import pandas as pd
from pathlib import Path
from PIL import Image

# Project root
ROOT = Path(".")

# Load original dataset manifest
df = pd.read_csv("data/manifests/image_metadata.csv")

# Output directory
output_dir = Path("data/processed/standardized_images")
output_dir.mkdir(parents=True, exist_ok=True)

new_paths = []
converted = 0

print("Starting image standardization...\n")

for _, row in df.iterrows():

    # Original image path
    source_path = Path(str(row["file_path"]))

    if not source_path.is_absolute():
        source_path = ROOT / source_path

    # Class-specific output folder
    label = str(row["label"]).lower()
    class_folder = output_dir / label
    class_folder.mkdir(parents=True, exist_ok=True)

    # Save every image as JPEG
    output_path = class_folder / (Path(row["file_path"]).stem + ".jpg")

    # Decode and standardize
    with Image.open(source_path) as image:
        image = image.convert("RGB")

        image.save(
            output_path,
            format="JPEG",
            quality=95,
            subsampling=0
        )

    new_paths.append(output_path.as_posix())
    converted += 1

# Create a new manifest; keep original labels and splits
standardized_df = df.copy()
standardized_df["file_path"] = new_paths

standardized_df.to_csv(
    "data/manifests/image_metadata_standardized.csv",
    index=False
)

print("Standardization completed!")
print("Images converted:", converted)
print("Output directory:", output_dir)
print("New manifest: data/manifests/image_metadata_standardized.csv")
