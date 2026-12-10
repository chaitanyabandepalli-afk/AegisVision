from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter


def transform_image(image: Image.Image, name: str) -> Image.Image:
    image = image.convert("RGB")
    if name == "original":
        return image.copy()
    if name == "jpeg_q75":
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=75, subsampling=2)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")
    if name == "resize_0_75":
        size = (max(1, round(image.width * 0.75)), max(1, round(image.height * 0.75)))
        return image.resize(size, Image.Resampling.BILINEAR).resize(image.size, Image.Resampling.BILINEAR)
    if name == "mild_blur":
        return image.filter(ImageFilter.GaussianBlur(radius=1))
    if name == "center_crop_90":
        width, height = image.size
        left = round(width * 0.05)
        top = round(height * 0.05)
        right = width - left
        bottom = height - top
        return image.crop((left, top, right, bottom)).resize((width, height), Image.Resampling.BILINEAR)
    if name == "png_conversion":
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")
    if name == "resolution_128":
        return image.resize((128, 128), Image.Resampling.BILINEAR)
    raise ValueError(f"Unknown robustness transformation: {name}")


def bootstrap_binary_metrics(
    actual: np.ndarray,
    probability: np.ndarray,
    threshold: float,
    iterations: int = 500,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(seed)
    accuracies = []
    balanced = []

    from sklearn.metrics import balanced_accuracy_score, accuracy_score

    for _ in range(iterations):
        indices = rng.integers(0, len(actual), len(actual))
        sample_actual = actual[indices]
        sample_probability = probability[indices]
        predicted = (sample_probability >= threshold).astype(int)
        accuracies.append(float(accuracy_score(sample_actual, predicted)))
        balanced.append(float(balanced_accuracy_score(sample_actual, predicted)))

    return {
        "iterations": iterations,
        "accuracy_mean": float(np.mean(accuracies)),
        "accuracy_std": float(np.std(accuracies)),
        "accuracy_ci95": [
            float(np.quantile(accuracies, 0.025)),
            float(np.quantile(accuracies, 0.975)),
        ],
        "balanced_accuracy_mean": float(np.mean(balanced)),
        "balanced_accuracy_std": float(np.std(balanced)),
        "balanced_accuracy_ci95": [
            float(np.quantile(balanced, 0.025)),
            float(np.quantile(balanced, 0.975)),
        ],
    }
