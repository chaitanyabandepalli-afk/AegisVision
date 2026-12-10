
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

# ----------------------------------------
# 1. Load manifest
# ----------------------------------------

manifest = pd.read_csv("data/manifests/image_metadata.csv")

rows = []

print("Inspecting images...")

# ----------------------------------------
# 2. Extract metadata
# ----------------------------------------

for _, row in manifest.iterrows():
    image_path = Path(row["file_path"])

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        rows.append({
            "label": row["label"],
            "split": row["split"],
            "width": width,
            "height": height,
            "aspect_ratio": width / height,
            "file_size_kb": image_path.stat().st_size / 1024,
            "pixel_count": width * height,
            "is_square": width == height
        })

    except Exception as error:
        print("Skipping:", image_path, error)

df = pd.DataFrame(rows)

# ----------------------------------------
# 3. Keep square images
# ----------------------------------------

square_df = df[df["is_square"]].copy()

print("\n========== SQUARE IMAGE SUBSET ==========")
print("Square images:", len(square_df))
print("\nClass counts:")
print(square_df["label"].value_counts())

# ----------------------------------------
# 4. Use dimensions and file size only
#    Aspect ratio is excluded because
#    every selected image has ratio 1.
# ----------------------------------------

features = [
    "width",
    "height",
    "file_size_kb",
    "pixel_count"
]

train_df = square_df[square_df["split"] == "train"]
val_df = square_df[square_df["split"] == "validation"]

print("\nTraining class counts:")
print(train_df["label"].value_counts())

print("\nValidation class counts:")
print(val_df["label"].value_counts())

# Check that both classes exist in each split
if (
    train_df["label"].nunique() < 2
    or val_df["label"].nunique() < 2
):
    print("\nNot enough examples from both classes.")
    print("A meaningful binary evaluation cannot be performed.")
else:

    X_train = train_df[features]
    y_train = train_df["label"]

    X_val = val_df[features]
    y_val = val_df["label"]

    # ----------------------------------------
    # 5. Train model
    # ----------------------------------------

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)

    fake_index = list(model.classes_).index("fake")

    # ----------------------------------------
    # 6. Evaluate
    # ----------------------------------------

    accuracy = accuracy_score(y_val, predictions)

    auc = roc_auc_score(
        (y_val == "fake").astype(int),
        probabilities[:, fake_index]
    )

    print("\n========== SQUARE SUBSET RESULTS ==========")
    print("Validation accuracy:", round(accuracy, 4))
    print("Validation ROC-AUC:", round(auc, 4))

    print("\nClassification report:")
    print(classification_report(
        y_val,
        predictions,
        zero_division=0
    ))

# ----------------------------------------
# 7. Save subset audit
# ----------------------------------------

report_path = Path("reports/square_subset_audit.csv")
report_path.parent.mkdir(parents=True, exist_ok=True)

square_df.to_csv(report_path, index=False)

print("\nSquare subset saved to:", report_path)
