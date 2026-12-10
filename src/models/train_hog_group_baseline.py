
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from skimage.feature import hog
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data/manifests/aegisvision_group_experiment_preprocessed_manifest.csv"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

df = pd.read_csv(MANIFEST)
df = df[df["processing_status"] == "success"].copy()

def extract_hog(path):
    with Image.open(path) as img:
        img = img.convert("L").resize((128, 128))
        arr = np.asarray(img, dtype=np.float32) / 255.0

    features = hog(
        arr,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )
    return features

print("Extracting HOG features...")
X = np.vstack([
    extract_hog(path)
    for path in df["processed_path"]
])

y = df["label"].to_numpy()
split = df["experiment_split"].to_numpy()

train = split == "train"
val = split == "validation"
test = split == "test"

print("Feature matrix:", X.shape)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
)

model.fit(X[train], y[train])

rows = []

for name, mask in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    pred = model.predict(X[mask])
    prob = model.predict_proba(X[mask])[:, 1]

    metrics = {
        "split": name,
        "accuracy": accuracy_score(y[mask], pred),
        "balanced_accuracy": balanced_accuracy_score(y[mask], pred),
        "f1": f1_score(y[mask], pred),
        "roc_auc": roc_auc_score(y[mask], prob)
    }

    rows.append(metrics)

    print("\n", name.upper())
    for key, value in metrics.items():
        if key != "split":
            print(key, round(value, 4))

results = pd.DataFrame(rows)
results.to_csv(
    REPORTS / "task2l_hog_baseline_metrics.csv",
    index=False
)

print("\nSaved:", REPORTS / "task2l_hog_baseline_metrics.csv")
print("Task 2L complete.")
