from __future__ import annotations

import io

from PIL import Image
from fastapi.testclient import TestClient

from app.backend.main import app


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True


def test_predict_valid_image():
    buffer = io.BytesIO()
    Image.new("RGB", (128, 128), (128, 128, 128)).save(buffer, format="PNG")

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("test.png", buffer.getvalue(), "image/png")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["class"] in {"Real", "AI-generated"}
    assert 0.0 <= payload["fake_probability"] <= 1.0
    assert payload["model_version"]
    assert payload["limitations"]


def test_reject_text_file():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )

    assert response.status_code == 415


def test_reject_corrupt_image():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("test.png", b"not an image", "image/png")},
        )

    assert response.status_code == 400


def test_model_info():
    with TestClient(app) as client:
        response = client.get("/model")

    assert response.status_code == 200
    payload = response.json()
    assert payload["model_status"] == "loaded"
    assert payload["model_version"]
    assert "PNG" in payload["supported_formats"]


def test_reject_oversized_upload():
    oversized = b"x" * (15 * 1024 * 1024 + 1)
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("large.png", oversized, "image/png")},
        )

    assert response.status_code == 413


def test_frontend_route():
    with TestClient(app) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert "AegisVision" in response.text


def test_static_assets():
    with TestClient(app) as client:
        css = client.get("/static/styles.css")
        javascript = client.get("/static/app.js")

    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"]
    assert javascript.status_code == 200
