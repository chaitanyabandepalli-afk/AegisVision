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

print("Extracting standardized residual features...")

for _, row in manifest.iterrows():

    image_path = Path(row["file_path"])

    image = cv2.imread(str(image_path))

    if image is None:
        print("Could not read:", image_path)
        continue

    image = cv2.resize(image, (256, 256))

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    gray_float = gray.astype(np.float32)

    blurred = cv2.GaussianBlur(
        gray_float,
        (5, 5),
        1
    )

    residual = gray_float - blurred

    residual_mean = np.mean(residual)
    residual_std = np.std(residual)
    residual_variance = np.var(residual)
    residual_abs_mean = np.mean(np.abs(residual))
    residual_rms = np.sqrt(np.mean(residual ** 2))

    residual_hist = cv2.calcHist(
        [np.abs(residual).astype(np.float32)],
        [0],
        None,
        [32],
        [0, 256]
    ).flatten()

    residual_hist = residual_hist / (
        residual_hist.sum() + 1e-8
    )

    laplacian = cv2.Laplacian(
        residual,
        cv2.CV_32F
    )

    laplacian_abs_mean = np.mean(
        np.abs(laplacian)
    )

    laplacian_std = np.std(laplacian)
    laplacian_variance = np.var(laplacian)

    image_features = [
        residual_mean,
        residual_std,
        residual_variance,
        residual_abs_mean,
        residual_rms
    ]

    image_features.extend(residual_hist)

    image_features.extend([
        laplacian_abs_mean,
        laplacian_std,
        laplacian_variance
    ])

    features.append(image_features)
    labels.append(row["label"])
    splits.append(row["split"])


Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

np.savez(
    "data/processed/standardized_residual_features.npz",
    X=np.array(features),
    y=np.array(labels),
    split=np.array(splits)
)

print("Residual feature extraction completed!")
print("Images processed:", len(features))
print("Feature count:", len(features[0]))
print(
    "Saved to data/processed/standardized_residual_features.npz"
)