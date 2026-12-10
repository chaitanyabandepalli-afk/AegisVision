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


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aegisvision.metrics import evaluate_binary
from aegisvision.robustness import bootstrap_binary_metrics, transform_image


def resolve_path(value: object) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def extract_hog(image: Image.Image) -> np.ndarray:
    grayscale = image.convert("L").resize((128, 128))
    pixels = np.asarray(grayscale, dtype=np.float32) / 255.0
    return hog(
        pixels,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )


def extract_resnet_features(images: list[Image.Image]) -> np.ndarray:
    try:
        import torch
        from torchvision import models
    except ImportError as error:
        raise RuntimeError("ResNet18 robustness requires torch and torchvision.") from error

    if not hasattr(extract_resnet_features, "_model"):
        weights = models.ResNet18_Weights.DEFAULT
        feature_model = models.resnet18(weights=weights)
        feature_model.fc = torch.nn.Identity()
        feature_model.eval()
        extract_resnet_features._model = feature_model
        extract_resnet_features._transform = weights.transforms()

    tensors = torch.stack(
        [
            extract_resnet_features._transform(image.convert("RGB"))
            for image in images
        ]
    )
    with torch.inference_mode():
        features = extract_resnet_features._model(tensors).cpu().numpy()
    return features.astype(np.float32)


def calibration_bins(actual: np.ndarray, probability: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    for index in range(bins):
        in_bin = (probability >= edges[index]) & (
            probability < edges[index + 1]
            if index < bins - 1
            else probability <= edges[index + 1]
        )
        if not in_bin.any():
            continue
        rows.append(
            {
                "bin_start": float(edges[index]),
                "bin_end": float(edges[index + 1]),
                "count": int(in_bin.sum()),
                "mean_probability": float(probability[in_bin].mean()),
                "observed_fake_fraction": float(actual[in_bin].mean()),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate visual model robustness and validity.")
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models" / "aegisvision_resnet18_feature_baseline.joblib",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "aegisvision_group_experiment_preprocessed_manifest.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "reports" / "reproducible_experiments" / "resnet18_feature_robustness.json",
    )
    args = parser.parse_args()

    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    output_path = args.output if args.output.is_absolute() else ROOT / args.output

    bundle = joblib.load(model_path)
    model = bundle["pipeline"]
    threshold = float(bundle["threshold"])
    model_name = str(bundle.get("model", "hog"))

    frame = pd.read_csv(manifest_path)
    test_frame = frame[
        (frame["processing_status"] == "success")
        & (frame["experiment_split"] == "test")
    ].copy()

    transformations = [
        "original",
        "jpeg_q75",
        "resize_0_75",
        "mild_blur",
        "center_crop_90",
        "png_conversion",
        "resolution_128",
    ]

    report = {
        "model": model_name,
        "threshold_source": "validation-selected",
        "threshold": threshold,
        "test_sample_count": int(len(test_frame)),
        "transformations": {},
        "per_generator": {},
        "limitations": [
            "Source/generator shift is limited to the available TIGAS generator groups.",
            "No external independent dataset was validated for this run.",
            "Bootstrap intervals are uncertainty estimates, not proof of real-world performance.",
        ],
    }

    original_probability = None
    original_actual = None

    for transformation in transformations:
        features = []
        actual = []
        groups = []
        failed = 0
        transformed_images = []
        transformed_metadata = []

        for _, row in test_frame.iterrows():
            path = resolve_path(row["processed_path"])
            try:
                with Image.open(path) as image:
                    transformed = transform_image(image, transformation)
                    if model_name == "resnet18_feature":
                        transformed_images.append(transformed)
                        transformed_metadata.append(
                            (int(row["label"]), str(row["generator_group"]))
                        )
                    else:
                        features.append(extract_hog(transformed))
                        actual.append(int(row["label"]))
                        groups.append(str(row["generator_group"]))
            except Exception:
                failed += 1

        if model_name == "resnet18_feature":
            batch_size = 32
            for start in range(0, len(transformed_images), batch_size):
                batch = transformed_images[start:start + batch_size]
                features.append(extract_resnet_features(batch))
            if features:
                features = [np.vstack(features)]
                actual = [item[0] for item in transformed_metadata]
                groups = [item[1] for item in transformed_metadata]

        if not features:
            continue

        matrix = np.vstack(features)
        probability = model.predict_proba(matrix)[:, 1]
        actual_array = np.asarray(actual, dtype=int)
        metrics = evaluate_binary(actual_array, probability, threshold)

        report["transformations"][transformation] = {
            "sample_count": int(len(actual)),
            "failed_images": failed,
            **metrics,
        }

        if transformation == "original":
            original_probability = probability
            original_actual = actual_array
            report["calibration_bins"] = calibration_bins(actual_array, probability)
            report["bootstrap"] = bootstrap_binary_metrics(
                actual_array,
                probability,
                threshold,
            )

        group_results = {}
        for group in sorted(set(groups)):
            group_mask = np.asarray([item == group for item in groups])
            group_metrics = evaluate_binary(
                actual_array[group_mask],
                probability[group_mask],
                threshold,
            )
            group_results[group] = {
                "sample_count": int(group_mask.sum()),
                **group_metrics,
            }
        if transformation == "original":
            report["per_generator"] = group_results

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("Robustness report:", output_path)


if __name__ == "__main__":
    main()
