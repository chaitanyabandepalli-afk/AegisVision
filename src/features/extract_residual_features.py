
import cv2
import numpy as np
import pandas as pd

from pathlib import Path


# -----------------------------------------
# 1. Extract residual features from image
# -----------------------------------------

def extract_residual_features(image_path):

    # Read image
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Resize to common dimensions
    image = cv2.resize(image, (256, 256))

    # Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Convert to float32 to avoid unsigned subtraction
    gray_float = gray.astype(np.float32)

    # -------------------------------------
    # 2. Apply Gaussian blur
    # -------------------------------------

    blurred = cv2.GaussianBlur(
        gray_float,
        (5, 5),
        1.0
    )

    # -------------------------------------
    # 3. Calculate residual
    # -------------------------------------

    residual = gray_float - blurred

    # -------------------------------------
    # 4. Extract residual statistics
    # -------------------------------------

    features = []

    # Mean
    features.append(np.mean(residual))

    # Standard deviation
    features.append(np.std(residual))

    # Variance
    features.append(np.var(residual))

    # Mean absolute residual
    features.append(np.mean(np.abs(residual)))

    # Root mean square residual
    features.append(
        np.sqrt(np.mean(residual ** 2))
    )

    # -------------------------------------
    # 5. Extract absolute residual histogram
    # -------------------------------------

    abs_residual = np.abs(residual)

    histogram = cv2.calcHist(
        [abs_residual.astype(np.float32)],
        [0],
        None,
        [32],
        [0, 256]
    )

    histogram = cv2.normalize(
        histogram,
        None
    ).flatten()

    features.extend(histogram)

    # -------------------------------------
    # 6. Laplacian residual features
    # -------------------------------------

    laplacian = cv2.Laplacian(
        residual,
        cv2.CV_32F
    )

    features.append(np.mean(np.abs(laplacian)))
    features.append(np.std(laplacian))
    features.append(np.var(laplacian))

    # -------------------------------------
    # 7. Return numerical feature vector
    # -------------------------------------

    return np.array(
        features,
        dtype=np.float32
    )


# -----------------------------------------
# 8. Load metadata
# -----------------------------------------

df = pd.read_csv(
    "data/manifests/image_metadata.csv"
)

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]

print("Training images:", len(train_df))
print("Validation images:", len(val_df))


# -----------------------------------------
# 9. Extract training features
# -----------------------------------------

X_train = []
y_train = []

print("\nExtracting residual training features...")

for _, row in train_df.iterrows():

    feature = extract_residual_features(
        row["file_path"]
    )

    X_train.append(feature)
    y_train.append(row["label"])

    if len(X_train) % 100 == 0:
        print("Training processed:", len(X_train))


# -----------------------------------------
# 10. Extract validation features
# -----------------------------------------

X_val = []
y_val = []

print("\nExtracting residual validation features...")

for _, row in val_df.iterrows():

    feature = extract_residual_features(
        row["file_path"]
    )

    X_val.append(feature)
    y_val.append(row["label"])

    if len(X_val) % 50 == 0:
        print("Validation processed:", len(X_val))


# -----------------------------------------
# 11. Convert into NumPy arrays
# -----------------------------------------

X_train = np.array(X_train)
X_val = np.array(X_val)

y_train = np.array(y_train)
y_val = np.array(y_val)


# -----------------------------------------
# 12. Save residual features
# -----------------------------------------

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

np.savez_compressed(
    output_dir / "residual_features.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val
)


# -----------------------------------------
# 13. Display report
# -----------------------------------------

print("\n========== RESIDUAL FEATURE REPORT ==========")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print("Features per image:", X_train.shape[1])

print("\nResidual features saved successfully!")
