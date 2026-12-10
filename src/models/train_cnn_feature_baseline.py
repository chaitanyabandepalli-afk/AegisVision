
from pathlib import Path

import pandas as pd
import numpy as np
from PIL import Image

import torch
from torchvision import models, transforms

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

weights = models.ResNet18_Weights.DEFAULT
cnn = models.resnet18(weights=weights)
cnn.fc = torch.nn.Identity()
cnn = cnn.to(device)
cnn.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

features = []

print("Extracting pretrained ResNet18 features...")

with torch.no_grad():
    for i, path in enumerate(df["processed_path"]):
        with Image.open(path) as img:
            img = img.convert("RGB")
            tensor = transform(img).unsqueeze(0).to(device)

        vector = cnn(tensor).cpu().numpy().flatten()
        features.append(vector)

        if (i + 1) % 500 == 0:
            print("Processed:", i + 1, "/", len(df))

X = np.vstack(features)
y = df["label"].to_numpy()
split = df["experiment_split"].to_numpy()

train = split == "train"
val = split == "validation"
test = split == "test"

print("Feature shape:", X.shape)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    )
)

print("Training classifier...")
model.fit(X[train], y[train])

rows = []

for name, mask in [
    ("train", train),
    ("validation", val),
    ("test", test)
]:
    pred = model.predict(X[mask])
    prob = model.predict_proba(X[mask])[:, 1]

    result = {
        "split": name,
        "accuracy": accuracy_score(y[mask], pred),
        "balanced_accuracy": balanced_accuracy_score(y[mask], pred),
        "f1": f1_score(y[mask], pred),
        "roc_auc": roc_auc_score(y[mask], prob)
    }

    rows.append(result)

    print("\n", name.upper())
    for key, value in result.items():
        if key != "split":
            print(key, round(value, 4))

results = pd.DataFrame(rows)
results.to_csv(
    REPORTS / "task2m_resnet18_feature_metrics.csv",
    index=False
)

print("\nSaved metrics.")
print("Task 2M complete.")
