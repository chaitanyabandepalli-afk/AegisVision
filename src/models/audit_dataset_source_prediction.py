
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data" / "manifests" / "aegisvision_combined_manifest.csv"

df = pd.read_csv(MANIFEST)

print("Extracting metadata...")

rows = []

for _, row in df.iterrows():
    path = ROOT / str(row["file_path"])

    with Image.open(path) as img:
        width, height = img.size

    rows.append({
        "image_id": row["image_id"],
        "dataset_source": row["dataset_source"],
        "label": row["label"],
        "width": width,
        "height": height,
        "aspect_ratio": width / height,
        "pixel_count": width * height,
        "file_size": path.stat().st_size
    })

metadata = pd.DataFrame(rows)

X = metadata[
    ["width", "height", "aspect_ratio", "pixel_count", "file_size"]
]

y = metadata["dataset_source"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000)
)

print("\nTraining source classifier...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n===== SOURCE PREDICTION RESULTS =====")
print("Accuracy:", round(accuracy_score(y_test, predictions), 4))

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(y_test, predictions))

print("\n===== CONFUSION MATRIX =====")
print(confusion_matrix(y_test, predictions))

OUTPUT = ROOT / "reports" / "dataset_source_prediction_audit.csv"

metadata.to_csv(OUTPUT, index=False)

print("\nMetadata audit saved to:", OUTPUT)
