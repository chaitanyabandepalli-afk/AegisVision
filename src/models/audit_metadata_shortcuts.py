
import pandas as pd
from pathlib import Path
from PIL import Image

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# ----------------------------------------
# 1. Load original manifest
# ----------------------------------------

manifest = pd.read_csv("data/manifests/image_metadata.csv")

rows = []

print("Inspecting images from the original manifest...")

# ----------------------------------------
# 2. Recompute metadata directly
# ----------------------------------------

for _, row in manifest.iterrows():

    image_path = Path(row["file_path"])

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        file_size_kb = image_path.stat().st_size / 1024

        rows.append({
            "label": row["label"],
            "split": row["split"],
            "width": width,
            "height": height,
            "aspect_ratio": width / height,
            "file_size_kb": file_size_kb,
            "pixel_count": width * height
        })

    except Exception as error:
        print("Could not inspect:", image_path, error)

df = pd.DataFrame(rows)

print("Images inspected:", len(df))
print("Split distribution:")
print(df["split"].value_counts())

# ----------------------------------------
# 3. Define metadata features
# ----------------------------------------

features = [
    "width",
    "height",
    "aspect_ratio",
    "file_size_kb",
    "pixel_count"
]

# ----------------------------------------
# 4. Split train and validation
# ----------------------------------------

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]

if train_df.empty or val_df.empty:
    raise ValueError("Train or validation data is empty.")

X_train = train_df[features]
y_train = train_df["label"]

X_val = val_df[features]
y_val = val_df["label"]

print("\nTraining images:", len(X_train))
print("Validation images:", len(X_val))

# ----------------------------------------
# 5. Build metadata-only classifier
# ----------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

# ----------------------------------------
# 6. Train
# ----------------------------------------

print("\nTraining metadata-only classifier...")

model.fit(X_train, y_train)

# ----------------------------------------
# 7. Evaluate
# ----------------------------------------

predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)

fake_index = list(model.classes_).index("fake")

accuracy = accuracy_score(y_val, predictions)

roc_auc = roc_auc_score(
    (y_val == "fake").astype(int),
    probabilities[:, fake_index]
)

# ----------------------------------------
# 8. Results
# ----------------------------------------

print("\n========== METADATA SHORTCUT AUDIT ==========")

print("Validation Accuracy:", round(accuracy, 4))
print("Validation ROC AUC:", round(roc_auc, 4))

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    zero_division=0
))

# ----------------------------------------
# 9. Save audit report
# ----------------------------------------

report_path = Path("reports/metadata_shortcut_audit.csv")
report_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(report_path, index=False)

print("\nMetadata audit saved to:", report_path)
