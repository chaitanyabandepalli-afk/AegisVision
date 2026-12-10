from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from aegisvision.robustness import bootstrap_binary_metrics, transform_image


def test_supported_transformations():
    image = Image.new("RGB", (256, 256), (100, 150, 200))
    names = [
        "original",
        "jpeg_q75",
        "resize_0_75",
        "mild_blur",
        "center_crop_90",
        "png_conversion",
        "resolution_128",
    ]

    for name in names:
        transformed = transform_image(image, name)
        assert transformed.mode == "RGB"
        assert transformed.width > 0
        assert transformed.height > 0


def test_unknown_transformation_raises():
    image = Image.new("RGB", (32, 32), (0, 0, 0))
    with pytest.raises(ValueError, match="Unknown robustness transformation"):
        transform_image(image, "nonexistent_transform")


def test_bootstrap_binary_metrics_deterministic():
    actual = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    probability = np.array([0.1, 0.2, 0.8, 0.7, 0.6, 0.9, 0.3, 0.4])

    first = bootstrap_binary_metrics(actual, probability, threshold=0.5, iterations=50, seed=42)
    second = bootstrap_binary_metrics(actual, probability, threshold=0.5, iterations=50, seed=42)

    assert first == second
    assert first["iterations"] == 50
    assert 0.0 <= first["accuracy_ci95"][0] <= first["accuracy_mean"] <= first["accuracy_ci95"][1] <= 1.0
    assert 0.0 <= first["balanced_accuracy_ci95"][0] <= first["balanced_accuracy_mean"] <= first["balanced_accuracy_ci95"][1] <= 1.0
