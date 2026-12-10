import pandas as pd
import numpy as np
import cv2

from pathlib import Path


manifest = pd.read_csv(
    "data/manifests/image_metadata_standardized.csv"
)

features = []
labels = []
splits = []

print("Extracting standardized image features...")

for _, row in manifest.iterrows():

    image_path = Path(row["file_path"])

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path)
        continue

    image = cv2.resize(image, (256, 256))

    # Color histograms
    color_features = []

    for channel in range(3):

        hist = cv2.calcHist(
            [image],
            [channel],
            None,
            [16],
            [0, 256]
        )

        hist = cv2.normalize(
            hist,
            hist
        ).flatten()

        color_features.extend(hist)

    # Grayscale features
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray_hist = cv2.calcHist(
        [gray],
        [0],
        None,
        [32],
        [0, 256]
    )

    gray_hist = cv2.normalize(
        gray_hist,
        gray_hist
    ).flatten()

    # Brightness
    brightness_mean = np.mean(gray)
    brightness_std = np.std(gray)

    # Edge features
    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    laplacian_variance = laplacian.var()

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    edge_density = np.mean(edges > 0)

    image_features = (
        color_features
        + list(gray_hist)
        + [
            brightness_mean,
            brightness_std,
            laplacian_variance,
            edge_density
        ]
    )

    features.append(image_features)
    labels.append(row["label"])
    splits.append(row["split"])


Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

np.savez(
    "data/processed/standardized_features.npz",
    X=np.array(features),
    y=np.array(labels),
    split=np.array(splits)
)

print("Feature extraction completed!")
print("Total images:", len(features))
print("Feature count:", len(features[0]))
print("Saved to data/processed/standardized_features.npz")