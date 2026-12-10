
from pathlib import Path
import os

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = (
    ROOT / "data" / "manifests"
    / "aegisvision_group_experiment_manifest.csv"
)

REPORT_DIR = ROOT / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = (64, 64)

# --------------------------------------------------
# LOAD MANIFEST
# --------------------------------------------------

print("=" * 60)
print("AEGISVISION - GROUP-SPLIT VISUAL-ONLY BASELINE")
print("=" * 60)

df = pd.read_csv(MANIFEST_PATH)

print("\nManifest columns:")
print(df.columns.tolist())

# Identify the image path column
path_candidates = [
    "file_path",
    "image_path",
    "filepath",
    "path",
    "source_path",
]

PATH_COLUMN = next(
    (column for column in path_candidates if column in df.columns),
    None,
)

if PATH_COLUMN is None:
    raise ValueError(
        "Could not identify image path column. "
        "Available columns: " + str(df.columns.tolist())
    )

required_columns = ["label", "experiment_split"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Missing required column: {column}")

print("\nSelected path column:", PATH_COLUMN)

# --------------------------------------------------
# RESOLVE IMAGE PATHS
# --------------------------------------------------

def resolve_image_path(value):
    if pd.isna(value):
        return None

    value = str(value).strip()
    path = Path(value)

    # Absolute path
    if path.is_absolute() and path.exists():
        return path

    # Relative to project root
    candidate = ROOT / path
    if candidate.exists():
        return candidate

    # Relative to downloaded TIGAS dataset
    candidate = ROOT / "data" / "raw" / "tigas" / "downloaded" / path
    if candidate.exists():
        return candidate

    # Search by filename in known data directories
    filename = path.name

    search_roots = [
        ROOT / "data" / "raw" / "tigas" / "downloaded",
        ROOT / "data" / "raw",
    ]

    for search_root in search_roots:
        if search_root.exists():
            matches = list(search_root.rglob(filename))
            if matches:
                return matches[0]

    return None


print("\nResolving image locations...")

df["resolved_path"] = df[PATH_COLUMN].apply(resolve_image_path)

missing_paths = df["resolved_path"].isna().sum()

print("Total manifest rows:", len(df))
print("Unresolved paths:", missing_paths)

# Use only experiment split rows
df = df[df["experiment_split"].isin(["train", "validation", "test"])].copy()

# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def extract_pixel_features(image_path):
    """
    Load image, convert to grayscale, resize to fixed
    dimensions, normalize pixel values, and flatten.

    Only image pixels are used as model features.
    Metadata columns are not passed to the model.
    """

    with Image.open(image_path) as image:
        image = ImageOps.exif_transpose(image)
        image = image.convert("L")
        image = image.resize(
            IMAGE_SIZE,
            Image.Resampling.LANCZOS,
        )

        pixels = np.asarray(image, dtype=np.float32)

    pixels = pixels / 255.0
    return pixels.flatten()


features = []
valid_rows = []
failed_images = 0

print("\nExtracting fixed-size grayscale pixel features...")

for index, row in df.iterrows():
    image_path = row["resolved_path"]

    if image_path is None:
        failed_images += 1
        continue

    try:
        feature_vector = extract_pixel_features(image_path)

        features.append(feature_vector)
        valid_rows.append(index)

    except Exception as error:
        failed_images += 1
        print(
            f"Could not process image: {image_path}\n"
            f"Reason: {error}"
        )

df = df.loc[valid_rows].copy()
X = np.asarray(features, dtype=np.float32)
y = df["label"].astype(int).to_numpy()

print("\nFeature extraction summary")
print("-------------------------")
print("Successfully processed:", len(df))
print("Failed images:", failed_images)
print("Feature matrix shape:", X.shape)
print("Features per image:", X.shape[1])

# --------------------------------------------------
# SPLIT DATA
# --------------------------------------------------

train_mask = df["experiment_split"].to_numpy() == "train"
val_mask = df["experiment_split"].to_numpy() == "validation"
test_mask = df["experiment_split"].to_numpy() == "test"

X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]

print("\nSplit sizes")
print("-----------")
print("Train:", len(y_train))
print("Validation:", len(y_val))
print("Test:", len(y_test))

print("\nTraining class counts:")
print(pd.Series(y_train).value_counts().sort_index())

# --------------------------------------------------
# TRAIN VISUAL-ONLY MODEL
# --------------------------------------------------

print("\nTraining Logistic Regression...")

model = LogisticRegression(
    max_iter=1000,
    solver="liblinear",
    random_state=42,
)

model.fit(X_train, y_train)

print("Model training completed.")

# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_split(split_name, X_split, y_split):
    predictions = model.predict(X_split)
    probabilities = model.predict_proba(X_split)[:, 1]

    metrics = {
        "split": split_name,
        "sample_count": len(y_split),
        "accuracy": accuracy_score(y_split, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_split, predictions
        ),
        "precision_fake": precision_score(
            y_split, predictions, zero_division=0
        ),
        "recall_fake": recall_score(
            y_split, predictions, zero_division=0
        ),
        "f1_fake": f1_score(
            y_split, predictions, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_split, probabilities),
    }

    matrix = confusion_matrix(
        y_split,
        predictions,
        labels=[0, 1],
    )

    print(f"\n========== {split_name.upper()} RESULTS ==========")

    for metric, value in metrics.items():
        if metric not in ["split", "sample_count"]:
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

    print("\nConfusion matrix")
    print("Rows = actual [real, fake]")
    print("Columns = predicted [real, fake]")
    print(matrix)

    return metrics, predictions, probabilities, matrix


all_metrics = []
prediction_records = []

for split_name, X_split, y_split, mask in [
    ("train", X_train, y_train, train_mask),
    ("validation", X_val, y_val, val_mask),
    ("test", X_test, y_test, test_mask),
]:

    metrics, predictions, probabilities, matrix = evaluate_split(
        split_name,
        X_split,
        y_split,
    )

    all_metrics.append(metrics)

    split_df = df.loc[mask].copy()

    split_df["actual_label"] = y_split
    split_df["predicted_label"] = predictions
    split_df["fake_probability"] = probabilities
    split_df["correct_prediction"] = (
        predictions == y_split
    )

    prediction_records.append(split_df)

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

metrics_df = pd.DataFrame(all_metrics)

metrics_path = (
    REPORT_DIR / "group_split_visual_only_metrics.csv"
)

metrics_df.to_csv(metrics_path, index=False)

predictions_df = pd.concat(
    prediction_records,
    ignore_index=True,
)

predictions_path = (
    REPORT_DIR / "group_split_visual_only_predictions.csv"
)

predictions_df.to_csv(predictions_path, index=False)

print("\n==========================================")
print("VISUAL-ONLY EXPERIMENT FINISHED")
print("==========================================")
print("Metrics saved to:", metrics_path)
print("Predictions saved to:", predictions_path)
