
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


# ----------------------------------------
# 1. Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = ROOT / "data/manifests/visual_only_manifest_clean.csv"

OUTPUT_PATH = ROOT / "data/features/visual_only_features.csv"

ERROR_PATH = ROOT / "reports/visual_feature_extraction_errors.csv"


# ----------------------------------------
# 2. Extract visual features from one image
# ----------------------------------------

def extract_features(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    # Resize all images to a common size
    image = cv2.resize(image, (256, 256))

    # Convert BGR to RGB
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = {}

    # ----------------------------------------
    # RGB channel statistics
    # ----------------------------------------

    for channel, name in enumerate(["red", "green", "blue"]):

        values = rgb[:, :, channel]

        features[f"{name}_mean"] = float(np.mean(values))
        features[f"{name}_std"] = float(np.std(values))

    # ----------------------------------------
    # Grayscale statistics
    # ----------------------------------------

    features["gray_mean"] = float(np.mean(gray))
    features["gray_std"] = float(np.std(gray))

    # ----------------------------------------
    # Image entropy
    # ----------------------------------------

    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [256],
        [0, 256]
    )

    probabilities = histogram.flatten()
    probabilities = probabilities / probabilities.sum()

    nonzero = probabilities[probabilities > 0]

    entropy = -np.sum(nonzero * np.log2(nonzero))

    features["gray_entropy"] = float(entropy)

    # ----------------------------------------
    # Edge strength
    # ----------------------------------------

    edges = cv2.Canny(gray, 100, 200)

    features["edge_density"] = float(np.mean(edges > 0))

    # ----------------------------------------
    # Laplacian variance
    # ----------------------------------------

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    features["laplacian_variance"] = float(
        laplacian.var()
    )

    # ----------------------------------------
    # RGB color histogram
    # 16 bins per channel = 48 features
    # ----------------------------------------

    for channel, name in enumerate(["red", "green", "blue"]):

        histogram = cv2.calcHist(
            [rgb],
            [channel],
            None,
            [16],
            [0, 256]
        )

        histogram = cv2.normalize(
            histogram,
            None,
            norm_type=cv2.NORM_L1
        )

        for bin_index, value in enumerate(histogram.flatten()):

            features[f"{name}_hist_{bin_index}"] = float(value)

    return features


# ----------------------------------------
# 3. Load clean manifest
# ----------------------------------------

manifest = pd.read_csv(MANIFEST_PATH)

print("Manifest loaded:", len(manifest), "images")


# ----------------------------------------
# 4. Process images
# ----------------------------------------

records = []
errors = []

for index, row in manifest.iterrows():

    image_path = Path(row["file_path"])

    # Handle paths stored relative to project root
    if not image_path.is_absolute():
        image_path = ROOT / image_path

    try:

        visual_features = extract_features(image_path)

        record = {
            "image_id": row["image_id"],
            "label": row["label"],
            "split": row["split"],
        }

        record.update(visual_features)

        records.append(record)

    except Exception as error:

        errors.append({
            "image_id": row["image_id"],
            "file_path": str(image_path),
            "error": str(error)
        })

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(manifest)} images")


# ----------------------------------------
# 5. Save extracted features
# ----------------------------------------

features_df = pd.DataFrame(records)

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

features_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ----------------------------------------
# 6. Save extraction errors
# ----------------------------------------

error_df = pd.DataFrame(
    errors,
    columns=["image_id", "file_path", "error"]
)

ERROR_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

error_df.to_csv(
    ERROR_PATH,
    index=False
)


# ----------------------------------------
# 7. Summary
# ----------------------------------------

print("\n========== VISUAL FEATURE EXTRACTION ==========")

print("Manifest images:", len(manifest))
print("Successfully extracted:", len(features_df))
print("Failed images:", len(error_df))
print("Feature columns:", len(features_df.columns) - 3)

print("\nLabel distribution:")
print(features_df["label"].value_counts())

print("\nSplit distribution:")
print(features_df["split"].value_counts())

print("\nOutput saved:", OUTPUT_PATH)
print("Error report saved:", ERROR_PATH)
