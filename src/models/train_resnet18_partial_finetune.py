from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import log_loss
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aegisvision.metrics import evaluate_binary, select_threshold


class ImageFrameDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, transform: transforms.Compose) -> None:
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.frame.iloc[index]
        with Image.open(row["processed_path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, int(row["label"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validation-selected ResNet18 layer4 fine-tuning experiment."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "aegisvision_group_experiment_preprocessed_manifest.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "reports" / "phase2_partial_finetune",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate test once after validation-based checkpoint selection.",
    )
    return parser.parse_args()


def validate_splits(frame: pd.DataFrame) -> None:
    required = {
        "label",
        "experiment_split",
        "generator_group",
        "processed_path",
        "processed_sha256",
        "processing_status",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Manifest is missing required columns: {sorted(missing)}")

    if not frame["experiment_split"].isin(["train", "validation", "test"]).all():
        raise ValueError("Manifest contains an unsupported experiment split.")
    if not frame["label"].isin([0, 1]).all():
        raise ValueError("Labels must be encoded as 0=real and 1=fake.")

    train = frame[frame["experiment_split"] == "train"]
    validation = frame[frame["experiment_split"] == "validation"]
    if train.empty or validation.empty:
        raise ValueError("Train and validation splits must both contain images.")

    train_groups = set(train["generator_group"].dropna().astype(str))
    validation_groups = set(validation["generator_group"].dropna().astype(str))
    if train_groups.intersection(validation_groups):
        raise ValueError("Generator groups overlap between train and validation.")

    for column in ("processed_sha256",):
        train_hashes = set(train[column].dropna().astype(str))
        validation_hashes = set(validation[column].dropna().astype(str))
        if train_hashes.intersection(validation_hashes):
            raise ValueError(f"Duplicate image hashes overlap across {column} splits.")


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, float]:
    model.eval()
    labels: list[int] = []
    probabilities: list[float] = []

    with torch.inference_mode():
        for images, batch_labels in loader:
            logits = model(images.to(device))
            probabilities.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            labels.extend(batch_labels.tolist())

    label_array = np.asarray(labels, dtype=np.int64)
    probability_array = np.asarray(probabilities, dtype=np.float64)
    loss = float(
        log_loss(
            label_array,
            np.column_stack((1 - probability_array, probability_array)),
            labels=[0, 1],
        )
    )
    return label_array, probability_array, loss


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise ValueError("epochs, patience, and batch-size must be positive.")
    if args.image_size < 32 or args.threads < 1:
        raise ValueError("image-size must be at least 32 and threads must be positive.")

    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    output_root = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    frame = pd.read_csv(manifest_path)
    frame = frame[
        (frame["processing_status"] == "success")
        & frame["experiment_split"].isin(["train", "validation", "test"])
    ].copy()
    validate_splits(frame)
    for image_path in frame["processed_path"]:
        if not Path(image_path).is_file():
            raise FileNotFoundError(f"Manifest image does not exist: {image_path}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True, warn_only=True)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )

    weights = models.ResNet18_Weights.DEFAULT
    cached_weights = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    if not cached_weights.is_file():
        raise FileNotFoundError(
            f"Cached pretrained weights not found at {cached_weights}; "
            "download them separately before running to avoid implicit downloads."
        )

    image_transform = transforms.Compose(
        [
            transforms.Resize((args.image_size, args.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    train_frame = frame[frame["experiment_split"] == "train"]
    validation_frame = frame[frame["experiment_split"] == "validation"]
    test_frame = frame[frame["experiment_split"] == "test"]
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        ImageFrameDataset(train_frame, image_transform),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    validation_loader = DataLoader(
        ImageFrameDataset(validation_frame, image_transform),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    test_loader = (
        DataLoader(
            ImageFrameDataset(test_frame, image_transform),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )
        if args.evaluate_test
        else None
    )

    model = models.resnet18(weights=weights)
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.layer4.parameters(), "lr": 1e-5},
            {"params": model.fc.parameters(), "lr": 1e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1
    )
    criterion = nn.CrossEntropyLoss()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_seed{args.seed}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    history: list[dict[str, float | int]] = []
    best_auc = -1.0
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_checkpoint = run_dir / "best_validation_model.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        sample_count = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * len(labels)
            sample_count += len(labels)

        validation_labels, validation_probabilities, validation_loss = evaluate(
            model, validation_loader, device
        )
        validation_auc = float(
            evaluate_binary(
                validation_labels, validation_probabilities, 0.5
            )["roc_auc"]
        )
        scheduler.step(validation_auc)
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": running_loss / sample_count,
            "validation_loss": validation_loss,
            "validation_roc_auc": validation_auc,
        }
        history.append(row)
        print(json.dumps(row), flush=True)

        if validation_auc > best_auc or (
            validation_auc == best_auc and validation_loss < best_loss
        ):
            best_auc = validation_auc
            best_loss = validation_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation_roc_auc": best_auc,
                    "validation_loss": best_loss,
                },
                best_checkpoint,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                break

    checkpoint = torch.load(best_checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    validation_labels, validation_probabilities, _ = evaluate(
        model, validation_loader, device
    )
    threshold = select_threshold(validation_labels, validation_probabilities)
    result: dict[str, object] = {
        "model": "resnet18_layer4_finetune",
        "seed": args.seed,
        "best_epoch": best_epoch,
        "selected_validation_threshold": threshold,
        "validation": evaluate_binary(
            validation_labels, validation_probabilities, threshold
        ),
    }
    validation_predictions = validation_frame.copy()
    validation_predictions["actual_label"] = validation_labels
    validation_predictions["fake_probability"] = validation_probabilities
    validation_predictions["predicted_label"] = (
        validation_probabilities >= threshold
    ).astype(int)
    validation_predictions.to_csv(run_dir / "validation_predictions.csv", index=False)

    if test_loader is not None:
        test_labels, test_probabilities, _ = evaluate(model, test_loader, device)
        result["test_retrospective"] = evaluate_binary(
            test_labels, test_probabilities, threshold
        )
        test_predictions = test_frame.copy()
        test_predictions["actual_label"] = test_labels
        test_predictions["fake_probability"] = test_probabilities
        test_predictions["predicted_label"] = (test_probabilities >= threshold).astype(int)
        test_predictions.to_csv(run_dir / "test_predictions.csv", index=False)

    config = {
        "manifest": str(manifest_path),
        "device": str(device),
        "epochs_requested": args.epochs,
        "batch_size": args.batch_size,
        "image_size": args.image_size,
        "seed": args.seed,
        "train_samples": len(train_frame),
        "validation_samples": len(validation_frame),
        "test_evaluated": args.evaluate_test,
        "generator_group_overlap_checked": True,
        "sha256_overlap_checked": True,
        "pretrained_weights": str(cached_weights),
    }
    (run_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(run_dir / "training_history.csv", index=False)
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"run_dir": str(run_dir), "metrics": result}, indent=2), flush=True)


if __name__ == "__main__":
    main()
