
import cv2
import numpy as np
import pandas as pd

from pathlib import Path


# ----------------------------------------
# 1. Extract features from one image
# ----------------------------------------

def extract_features(image_path):

    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Resize images to a common size
    image = cv2.resize(image, (256, 256))

    # Convert BGR to RGB
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    features = []

    # ------------------------------------
    # RGB histograms: 16 bins per channel
    # ------------------------------------

    for channel in range(3):

        histogram = cv2.calcHist(
            [rgb],
            [channel],
            None,
            [16],
            [0, 256]
        )

        histogram = cv2.normalize(
            histogram,
            None
        ).flatten()

        features.extend(histogram)

    # ------------------------------------
    # Grayscale histogram: 32 bins
    # ------------------------------------

    gray_histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [32],
        [0, 256]
    )

    gray_histogram = cv2.normalize(
        gray_histogram,
        None
    ).flatten()

    features.extend(gray_histogram)

    # ------------------------------------
    # Brightness statistics
    # ------------------------------------

    features.append(np.mean(gray))
    features.append(np.std(gray))

    # ------------------------------------
    # Laplacian variance
    # ------------------------------------

    laplacian = cv2.Laplacian(
        gray,
        cv2.CV_64F
    )

    features.append(laplacian.var())

    # ------------------------------------
    # Edge density
    # ------------------------------------

    edges = cv2.Canny(
        gray,
        100,
        200
    )

    edge_density = np.mean(edges > 0)

    features.append(edge_density)

    return np.array(features, dtype=np.float32)


# ----------------------------------------
# 2. Load dataset metadata
# ----------------------------------------

csv_path = "data/manifests/image_metadata.csv"

df = pd.read_csv(csv_path)

print("Metadata loaded:", len(df))


# ----------------------------------------
# 3. Select training and validation data
# ----------------------------------------

train_df = df[df["split"] == "train"].copy()

val_df = df[df["split"] == "validation"].copy()

print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# ----------------------------------------
# 4. Extract training features
# ----------------------------------------

X_train = []
y_train = []

print("\nExtracting training features...")

for index, row in train_df.iterrows():

    feature_vector = extract_features(
        row["file_path"]
    )

    X_train.append(feature_vector)
    y_train.append(row["label"])

    if (len(X_train)) % 100 == 0:
        print("Training processed:", len(X_train))


# ----------------------------------------
# 5. Extract validation features
# ----------------------------------------

X_val = []
y_val = []

print("\nExtracting validation features...")

for index, row in val_df.iterrows():

    feature_vector = extract_features(
        row["file_path"]
    )

    X_val.append(feature_vector)
    y_val.append(row["label"])

    if len(X_val) % 50 == 0:
        print("Validation processed:", len(X_val))


# ----------------------------------------
# 6. Convert lists into NumPy arrays
# ----------------------------------------

X_train = np.array(X_train)
X_val = np.array(X_val)

y_train = np.array(y_train)
y_val = np.array(y_val)


# ----------------------------------------
# 7. Save extracted features
# ----------------------------------------

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    output_dir / "baseline_features.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val
)


# ----------------------------------------
# 8. Display final information
# ----------------------------------------

print("\n========== FEATURE EXTRACTION REPORT ==========")

print("Training feature shape:", X_train.shape)
print("Validation feature shape:", X_val.shape)

print("Features per image:", X_train.shape[1])

print("\nFeatures saved successfully!")
