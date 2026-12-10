from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import logging
from pathlib import Path
import threading

from PIL import Image
from fastapi.testclient import TestClient

import app.backend.main as backend_main
from app.backend.main import app


def _image_bytes(image_format: str, size: tuple[int, int] = (32, 32), mode: str = "RGB") -> bytes:
    buffer = io.BytesIO()
    if mode == "RGBA":
        color = (128, 128, 128, 200)
    elif mode == "L":
        color = 128
    elif mode == "P":
        Image.new("RGB", size, (128, 128, 128)).convert("P").save(buffer, format=image_format)
        return buffer.getvalue()
    else:
        color = (128, 128, 128)
    Image.new(mode, size, color).save(buffer, format=image_format)
    return buffer.getvalue()


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["model_loaded"] is True
    assert payload["weights_cached"] is True


def test_predict_valid_image():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("test.png", _image_bytes("PNG", (128, 128)), "image/png")},
        )

    assert response.status_code == 200
    payload = response.json()
    assert payload["class"] in {"Real", "AI-generated"}
    assert 0.0 <= payload["fake_probability"] <= 1.0
    assert payload["model_version"] == "aegisvision_resnet18_feature_v1"
    assert payload["limitations"]


def test_reject_text_file():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )

    assert response.status_code == 415


def test_reject_empty_upload():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("empty.png", b"", "image/png")},
        )

    assert response.status_code == 400


def test_reject_corrupt_image():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("test.png", b"not an image", "image/png")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Corrupt or unsupported image."


def test_reject_truncated_png():
    truncated = _image_bytes("PNG")[:24]
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("truncated.png", truncated, "image/png")},
        )

    assert response.status_code == 400
    assert response.json()["detail"] == "Corrupt or unsupported image."


def test_reject_mime_format_mismatch():
    jpeg_payload = _image_bytes("JPEG")
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("disguised.png", jpeg_payload, "image/png")},
        )

    assert response.status_code == 415
    assert "MIME" in response.json()["detail"]


def test_reject_unsupported_image_mime_and_format():
    gif_payload = _image_bytes("GIF")
    with TestClient(app) as client:
        svg_response = client.post(
            "/predict",
            files={"file": ("vector.svg", b"<svg></svg>", "image/svg+xml")},
        )
        gif_response = client.post(
            "/predict",
            files={"file": ("anim.gif", gif_payload, "image/gif")},
        )

    assert svg_response.status_code == 415
    assert gif_response.status_code == 415


def test_reject_excessive_pixel_dimensions(monkeypatch):
    monkeypatch.setattr(backend_main, "MAX_IMAGE_PIXELS", 100)
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("large_dims.png", _image_bytes("PNG", (20, 20)), "image/png")},
        )

    assert response.status_code == 413
    assert "pixel limit" in response.json()["detail"].lower()


def test_reject_decompression_bomb_error(monkeypatch):
    from PIL import PngImagePlugin

    def raise_bomb(self, *args, **kwargs):
        raise Image.DecompressionBombError("internal bomb details")

    monkeypatch.setattr(PngImagePlugin.PngImageFile, "verify", raise_bomb)
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("bomb.png", _image_bytes("PNG"), "image/png")},
        )

    assert response.status_code == 413
    assert "internal bomb details" not in response.text


def test_model_info():
    with TestClient(app) as client:
        response = client.get("/model")

    assert response.status_code == 200
    payload = response.json()
    assert payload["model_status"] == "loaded"
    assert payload["model_version"] == "aegisvision_resnet18_feature_v1"
    assert payload["threshold"] == 0.4149999999999999
    assert "PNG" in payload["supported_formats"]


def test_health_and_model_do_not_trigger_feature_download(monkeypatch):
    def fail_if_called(_application):
        raise AssertionError("Feature model load must not be triggered by health/model checks")

    monkeypatch.setattr(backend_main, "load_feature_model", fail_if_called)
    with TestClient(app) as client:
        health_response = client.get("/health")
        model_response = client.get("/model")

    assert health_response.status_code == 200
    assert health_response.json()["feature_model_ready"] is False
    assert model_response.status_code == 200
    assert model_response.json()["feature_model_ready"] is False


def test_health_degraded_when_weights_uncached(monkeypatch):
    monkeypatch.setattr(backend_main, "are_feature_weights_cached", lambda: False)
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["weights_cached"] is False


def test_unavailable_model_returns_sanitized_status():
    with TestClient(app) as client:
        original_model = app.state.model
        app.state.model = None
        try:
            health_response = client.get("/health")
            model_response = client.get("/model")
            predict_response = client.post(
                "/predict",
                files={"file": ("test.png", _image_bytes("PNG"), "image/png")},
            )
        finally:
            app.state.model = original_model

    assert health_response.status_code == 200
    assert health_response.json()["model_loaded"] is False
    assert health_response.json()["status"] == "degraded"
    assert model_response.status_code == 200
    assert model_response.json()["model_status"] == "not_loaded"
    assert predict_response.status_code == 503
    assert predict_response.json()["detail"] == "Model is not ready."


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


def test_security_headers_and_cors():
    with TestClient(app) as client:
        home = client.get("/")
        local_cors = client.get("/health", headers={"Origin": "http://127.0.0.1:8000"})
        evil_cors = client.get("/health", headers={"Origin": "https://evil.example"})

    for header, expected in [
        ("x-content-type-options", "nosniff"),
        ("x-frame-options", "DENY"),
        ("referrer-policy", "no-referrer"),
    ]:
        assert home.headers[header] == expected
        assert local_cors.headers[header] == expected

    csp = home.headers["content-security-policy"]
    assert "default-src 'self'" in csp
    assert "img-src 'self' blob:" in csp
    assert "unsafe-inline" not in csp
    assert local_cors.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"
    assert "access-control-allow-origin" not in evil_cors.headers


def test_frontend_js_uses_safe_dom_and_revokes_object_urls():
    js_path = Path(__file__).resolve().parents[1] / "app" / "frontend" / "app.js"
    source = js_path.read_text(encoding="utf-8")

    assert "innerHTML" not in source
    assert "URL.revokeObjectURL(" in source
    assert "textContent" in source
    assert '"image/jpg"' in source
    assert "isValidPredictionPayload" in source
    assert "AbortController" in source
    assert "activeRequestController !== controller" in source
    assert "analyzeButton.disabled = !selectedFile" in source


def test_predict_all_supported_formats_and_modes():
    cases = [
        ("sample.png", _image_bytes("PNG", (64, 64), "RGBA"), "image/png"),
        ("gray.png", _image_bytes("PNG", (64, 64), "L"), "image/png; charset=utf-8"),
        ("palette.png", _image_bytes("PNG", (64, 64), "P"), "image/png"),
        ("sample.jpg", _image_bytes("JPEG", (64, 64)), "image/jpg"),
        ("sample.bmp", _image_bytes("BMP", (64, 64)), "image/x-ms-bmp"),
        ("sample.tiff", _image_bytes("TIFF", (64, 64)), "image/tiff"),
        ("sample.webp", _image_bytes("WEBP", (64, 64)), "image/webp"),
    ]
    with TestClient(app) as client:
        for filename, payload_bytes, media_type in cases:
            response = client.post(
                "/predict",
                files={"file": (filename, payload_bytes, media_type)},
            )
            assert response.status_code == 200, f"Failed for {filename} ({media_type})"
            body = response.json()
            assert body["class"] in {"Real", "AI-generated"}
            assert 0.0 <= body["fake_probability"] <= 1.0
            assert 0.0 <= body["confidence"] <= 1.0


def test_reject_malformed_multipart_requests():
    with TestClient(app) as client:
        missing_field = client.post("/predict", files={"wrong": ("a.png", _image_bytes("PNG"), "image/png")})
        non_multipart = client.post("/predict", json={"file": "not_multipart"})

    assert missing_field.status_code == 422
    assert non_multipart.status_code == 422


def test_feature_load_failure_sanitized_and_logged(monkeypatch, caplog):
    def fail_resnet(*args, **kwargs):
        raise OSError("C:/secret/weights/path offline")

    with TestClient(app) as client:
        orig_ready = app.state.feature_model_ready
        orig_model = app.state.feature_model
        orig_transform = app.state.feature_transform
        app.state.feature_model_ready = False
        app.state.feature_model = None
        app.state.feature_transform = None
        monkeypatch.setattr(backend_main.models, "resnet18", fail_resnet)
        try:
            with caplog.at_level(logging.ERROR, logger="aegisvision.api"):
                response = client.post(
                    "/predict",
                    files={"file": ("test.png", _image_bytes("PNG"), "image/png")},
                )
        finally:
            app.state.feature_model_ready = orig_ready
            app.state.feature_model = orig_model
            app.state.feature_transform = orig_transform

    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not ready."
    assert "secret" not in response.text
    assert any("Inference failed" in record.message for record in caplog.records)


def test_inference_failure_sanitized_and_logged(caplog):
    class FailingClassifier:
        def predict_proba(self, _features):
            raise RuntimeError("C:/internal/traceback/leak")

    with TestClient(app) as client:
        original_model = app.state.model
        app.state.model = FailingClassifier()
        try:
            with caplog.at_level(logging.ERROR, logger="aegisvision.api"):
                response = client.post(
                    "/predict",
                    files={"file": ("test.png", _image_bytes("PNG"), "image/png")},
                )
        finally:
            app.state.model = original_model

    assert response.status_code == 503
    assert response.json()["detail"] == "Model is not ready."
    assert "internal" not in response.text
    assert any("Inference failed" in record.message for record in caplog.records)


def test_concurrent_predict_requests_and_determinism(monkeypatch):
    payload_bytes = _image_bytes("PNG", (64, 64))
    worker_count = 4
    barrier = threading.Barrier(worker_count, timeout=10.0)
    init_calls = 0
    original_resnet18 = backend_main.models.resnet18
    original_extract = backend_main.extract_resnet18_features

    def synchronized_extract(image):
        barrier.wait()
        return original_extract(image)

    def counted_resnet18(*args, **kwargs):
        nonlocal init_calls
        init_calls += 1
        return original_resnet18(*args, **kwargs)

    monkeypatch.setattr(backend_main, "extract_resnet18_features", synchronized_extract)
    monkeypatch.setattr(backend_main.models, "resnet18", counted_resnet18)
    with TestClient(app) as client:
        app.state.feature_model_ready = False
        app.state.feature_model = None
        app.state.feature_transform = None

        def send_request(_idx):
            return client.post(
                "/predict",
                files={"file": ("concurrent.png", payload_bytes, "image/png")},
            )

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            responses = list(executor.map(send_request, range(worker_count)))

    assert all(resp.status_code == 200 for resp in responses)
    probabilities = {resp.json()["fake_probability"] for resp in responses}
    classes = {resp.json()["class"] for resp in responses}
    assert len(probabilities) == 1
    assert len(classes) == 1
    assert init_calls == 1


def test_cors_allows_localhost_dev_ports():
    with TestClient(app) as client:
        localhost_cors = client.get("/health", headers={"Origin": "http://localhost:3000"})

    assert localhost_cors.headers.get("access-control-allow-origin") == "http://localhost:3000"
