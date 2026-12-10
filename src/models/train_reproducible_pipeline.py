from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aegisvision.metrics import evaluate_binary, select_threshold


def resolve_path(value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def extract_hog(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        grayscale = image.convert("L").resize(image_size)
        pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
    return hog(
        pixels,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )


def extract_pixel(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    with Image.open(path) as image:
        grayscale = image.convert("L").resize(image_size)
        pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
    return pixels.flatten()


def extract_resnet18_features(frame: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    try:
        import torch
        from torchvision import models, transforms
    except ImportError as error:
        raise RuntimeError("ResNet18 features require torch and torchvision.") from error

    weights = models.ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval()

    transform = weights.transforms()
    feature_rows = []
    valid_indices = []

    for index, row in frame.iterrows():
        path = resolve_path(row["processed_path"])
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                tensor = transform(rgb).unsqueeze(0)
            with torch.inference_mode():
                vector = model(tensor).squeeze(0).cpu().numpy()
            feature_rows.append(vector)
            valid_indices.append(index)
        except Exception:
            continue

    valid = frame.loc[valid_indices].copy()
    features = np.vstack(feature_rows).astype(np.float32)
    return features, valid


def load_features(frame: pd.DataFrame, model_name: str, image_size: tuple[int, int]) -> tuple[np.ndarray, pd.DataFrame]:
    feature_rows = []
    valid_indices = []
    errors = []

    extractor = extract_hog if model_name == "hog" else extract_pixel

    if model_name == "resnet18_feature":
        return extract_resnet18_features(frame)

    for index, row in frame.iterrows():
        path = resolve_path(row["processed_path"])
        if not path.is_file():
            errors.append({"index": index, "path": str(path), "error": "missing"})
            continue
        try:
            feature_rows.append(extractor(path, image_size))
            valid_indices.append(index)
        except Exception as error:
            errors.append({"index": index, "path": str(path), "error": str(error)})

    valid = frame.loc[valid_indices].copy()
    features = np.vstack(feature_rows).astype(np.float32)
    return features, valid


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a reproducible visual baseline.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "training_config.json")
    parser.add_argument("--model", choices=["hog", "pixel", "resnet18_feature"], default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    args = parser.parse_args()

    config_path = args.config if args.config.is_absolute() else ROOT / args.config
    config = json.loads(config_path.read_text(encoding="utf-8"))

    model_name = args.model or config.get("model", "hog")
    seeds = args.seeds or config.get("seeds", [42])
    image_size = tuple(config.get("image_size", [128, 128]))

    manifest_path = ROOT / config["manifest"]
    frame = pd.read_csv(manifest_path)
    frame = frame[
        (frame["processing_status"] == "success")
        & frame["experiment_split"].isin(["train", "validation", "test"])
    ].copy()

    features, valid = load_features(frame, model_name, image_size)
    labels = valid["label"].astype(int).to_numpy()
    splits = valid["experiment_split"].to_numpy()
    generator_groups = valid["generator_group"].to_numpy()

    train_mask = splits == "train"
    validation_mask = splits == "validation"
    test_mask = splits == "test"

    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise RuntimeError("Train, validation, and test splits must all be populated.")

    output_dir = ROOT / config["output_dir"]
    model_dir = ROOT / config["model_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    seed_metrics = []
    final_model = None
    threshold = None

    for seed in seeds:
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=int(config.get("max_iter", 2000)),
                class_weight="balanced",
                random_state=int(seed),
            ),
        )
        model.fit(features[train_mask], labels[train_mask])

        validation_probability = model.predict_proba(features[validation_mask])[:, 1]
        seed_threshold = select_threshold(labels[validation_mask], validation_probability)

        seed_row = {"seed": seed, "threshold": seed_threshold}
        for split_name, mask in [
            ("train", train_mask),
            ("validation", validation_mask),
            ("test", test_mask),
        ]:
            probability = model.predict_proba(features[mask])[:, 1]
            metrics = evaluate_binary(labels[mask], probability, seed_threshold)
            seed_row[split_name] = metrics

        seed_metrics.append(seed_row)
        if int(seed) == int(seeds[0]):
            final_model = model
            threshold = seed_threshold

    thresholded_predictions = []
    for split_name, mask in [
        ("train", train_mask),
        ("validation", validation_mask),
        ("test", test_mask),
    ]:
        probability = final_model.predict_proba(features[mask])[:, 1]
        predicted = (probability >= threshold).astype(int)
        part = valid.loc[mask].copy()
        part["actual_label"] = labels[mask]
        part["predicted_label"] = predicted
        part["fake_probability"] = probability
        part["correct_prediction"] = predicted == labels[mask]
        part["split"] = split_name
        part["model"] = model_name
        thresholded_predictions.append(part)

    predictions = pd.concat(thresholded_predictions, ignore_index=True)
    predictions_path = output_dir / f"{model_name}_predictions.csv"
    predictions.to_csv(predictions_path, index=False)

    split_rows = []
    for split_name in ["train", "validation", "test"]:
        split_predictions = predictions[predictions["split"] == split_name]
        split_rows.append({
            "split": split_name,
            "sample_count": int(len(split_predictions)),
            "accuracy": float((split_predictions["actual_label"] == split_predictions["predicted_label"]).mean()),
        })
    pd.DataFrame(split_rows).to_csv(output_dir / f"{model_name}_metrics.csv", index=False)

    aggregate = {"model": model_name, "threshold": threshold, "seeds": seed_metrics}
    summary_path = output_dir / f"{model_name}_seed_summary.json"
    summary_path.write_text(json.dumps(aggregate, indent=2), encoding="utf-8")

    joblib.dump(
        {
            "pipeline": final_model,
            "model": model_name,
            "threshold": threshold,
            "image_size": image_size,
            "seeds": seeds,
            "manifest": str(manifest_path),
        },
        model_dir / f"aegisvision_{model_name}_baseline.joblib",
    )

    print(json.dumps(aggregate, indent=2))
    print("Predictions:", predictions_path)
    print("Summary:", summary_path)


if __name__ == "__main__":
    main()
