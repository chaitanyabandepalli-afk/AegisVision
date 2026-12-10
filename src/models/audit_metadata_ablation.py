
import pandas as pd
from pathlib import Path
from PIL import Image

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

# ----------------------------------------
# 1. Load manifest and extract metadata
# ----------------------------------------

manifest = pd.read_csv("data/manifests/image_metadata.csv")

rows = []

print("Extracting image metadata...")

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
        print("Skipping:", image_path, error)

df = pd.DataFrame(rows)

# ----------------------------------------
# 2. Define feature groups
# ----------------------------------------

feature_groups = {
    "Width only": ["width"],
    "Height only": ["height"],
    "Aspect ratio only": ["aspect_ratio"],
    "File size only": ["file_size_kb"],
    "Pixel count only": ["pixel_count"],
    "Dimensions": ["width", "height"],
    "Resolution and size": ["pixel_count", "file_size_kb"],
    "All metadata": [
        "width",
        "height",
        "aspect_ratio",
        "file_size_kb",
        "pixel_count"
    ]
}

train_df = df[df["split"] == "train"]
val_df = df[df["split"] == "validation"]

y_train = train_df["label"]
y_val = val_df["label"]

results = []

# ----------------------------------------
# 3. Train separate models
# ----------------------------------------

for group_name, features in feature_groups.items():

    X_train = train_df[features]
    X_val = val_df[features]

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

    accuracy = accuracy_score(y_val, predictions)

    auc = roc_auc_score(
        (y_val == "fake").astype(int),
        probabilities[:, fake_index]
    )

    results.append({
        "feature_group": group_name,
        "features": ", ".join(features),
        "accuracy": round(accuracy, 4),
        "roc_auc": round(auc, 4)
    })

# ----------------------------------------
# 4. Display and save results
# ----------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="roc_auc",
    ascending=False
)

print("\n========== METADATA ABLATION RESULTS ==========")
print(results_df.to_string(index=False))

report_path = Path("reports/metadata_ablation_results.csv")
report_path.parent.mkdir(parents=True, exist_ok=True)

results_df.to_csv(report_path, index=False)

print("\nResults saved to:", report_path)
