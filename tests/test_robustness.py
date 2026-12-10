from __future__ import annotations

from PIL import Image

from aegisvision.robustness import transform_image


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
