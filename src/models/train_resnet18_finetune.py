
from pathlib import Path

import pandas as pd
import numpy as np
from PIL import Image

import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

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

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])

class ImageDataset(Dataset):
    def __init__(self, frame):
        self.frame = frame.reset_index(drop=True)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]

        with Image.open(row["processed_path"]) as img:
            img = img.convert("RGB")
            x = transform(img)

        return x, int(row["label"])

train_df = df[df["experiment_split"] == "train"]
val_df = df[df["experiment_split"] == "validation"]
test_df = df[df["experiment_split"] == "test"]

train_loader = DataLoader(
    ImageDataset(train_df),
    batch_size=32,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    ImageDataset(val_df),
    batch_size=32,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    ImageDataset(test_df),
    batch_size=32,
    shuffle=False,
    num_workers=0
)

model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

# Freeze pretrained convolutional layers initially
for param in model.parameters():
    param.requires_grad = False

model.fc = nn.Linear(model.fc.in_features, 2)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

EPOCHS = 5

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(
        f"Epoch {epoch + 1}/{EPOCHS}, "
        f"loss={total_loss / len(train_loader):.4f}"
    )

def evaluate(loader, name):
    model.eval()
    actual = []
    predictions = []
    probabilities = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]

            predictions.extend(
                outputs.argmax(dim=1).cpu().numpy()
            )
            probabilities.extend(probs.cpu().numpy())
            actual.extend(labels.numpy())

    actual = np.array(actual)
    predictions = np.array(predictions)
    probabilities = np.array(probabilities)

    result = {
        "split": name,
        "accuracy": accuracy_score(actual, predictions),
        "balanced_accuracy": balanced_accuracy_score(actual, predictions),
        "f1": f1_score(actual, predictions),
        "roc_auc": roc_auc_score(actual, probabilities)
    }

    print("\n", name.upper())
    for key, value in result.items():
        if key != "split":
            print(key, round(value, 4))

    return result

results = [
    evaluate(val_loader, "validation"),
    evaluate(test_loader, "test")
]

pd.DataFrame(results).to_csv(
    REPORTS / "task2n_resnet18_finetune_metrics.csv",
    index=False
)

torch.save(
    model.state_dict(),
    REPORTS / "task2n_resnet18_finetuned.pth"
)

print("\nTask 2N complete.")
