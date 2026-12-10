from __future__ import annotations

import io
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool
from torchvision import models


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

MODEL_PATH = ROOT / "models" / "aegisvision_resnet18_feature_baseline.joblib"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
SUPPORTED_FORMATS = {"PNG", "JPEG", "BMP", "TIFF", "WEBP"}
MIME_TO_FORMATS = {
    "image/png": {"PNG"},
    "image/jpeg": {"JPEG"},
    "image/jpg": {"JPEG"},
    "image/bmp": {"BMP"},
    "image/x-ms-bmp": {"BMP"},
    "image/x-bmp": {"BMP"},
    "image/tiff": {"TIFF"},
    "image/webp": {"WEBP"},
}
DEFAULT_CORS_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"
STRICT_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' blob:; "
    "connect-src 'self'; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "form-action 'self'; "
    "frame-ancestors 'none'"
)
FEATURE_MODEL_LOCK = threading.Lock()
logger = logging.getLogger("aegisvision.api")


def get_cached_resnet18_weights_path() -> Path:
    weights = models.ResNet18_Weights.DEFAULT
    return Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name


def are_feature_weights_cached() -> bool:
    try:
        return get_cached_resnet18_weights_path().is_file()
    except Exception as error:
        logger.warning("Failed checking ResNet18 weight cache availability: %s", type(error).__name__)
        return False


def is_classifier_loaded(application: FastAPI) -> bool:
    return (
        getattr(application.state, "model", None) is not None
        and getattr(application.state, "threshold", None) is not None
    )


def normalize_content_type(content_type: str | None) -> str:
    return (content_type or "").split(";", 1)[0].strip().lower()


@asynccontextmanager
async def lifespan(application: FastAPI):
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"ResNet18 feature model is missing: {MODEL_PATH}. "
            "Run train_reproducible_pipeline.py --model resnet18_feature first."
        )
    bundle = joblib.load(MODEL_PATH)
    application.state.model = bundle["pipeline"]
    application.state.threshold = float(bundle["threshold"])
    application.state.model_version = "aegisvision_resnet18_feature_v1"
    application.state.model_type = "ResNet18 pretrained features + standardized Logistic Regression"
    application.state.feature_model = None
    application.state.feature_transform = None
    application.state.feature_model_ready = False
    logger.info(
        "AegisVision API started (model_version=%s, threshold=%.4f, weights_cached=%s)",
        application.state.model_version,
        application.state.threshold,
        are_feature_weights_cached(),
    )
    yield
    application.state.model = None
    application.state.feature_model = None
    application.state.feature_transform = None
    application.state.feature_model_ready = False
    logger.info("AegisVision API shutdown completed")


app = FastAPI(
    title="AegisVision Inference API",
    version="1.0.0",
    lifespan=lifespan,
)

cors_origins_env = os.getenv("AEGISVISION_CORS_ORIGINS", "")
configured_origins = [origin.strip() for origin in cors_origins_env.split(",") if origin.strip()]
if configured_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=configured_origins,
        allow_methods=["POST", "GET"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=DEFAULT_CORS_ORIGIN_REGEX,
        allow_methods=["POST", "GET"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    if request.url.path not in {"/docs", "/redoc", "/openapi.json"}:
        response.headers.setdefault("Content-Security-Policy", STRICT_CSP)
    return response


def load_feature_model(application: FastAPI) -> None:
    if getattr(application.state, "feature_model_ready", False):
        return

    with FEATURE_MODEL_LOCK:
        if getattr(application.state, "feature_model_ready", False):
            return
        started = time.perf_counter()
        weights = models.ResNet18_Weights.DEFAULT
        feature_model = models.resnet18(weights=weights)
        feature_model.fc = torch.nn.Identity()
        feature_model.eval()
        application.state.feature_model = feature_model
        application.state.feature_transform = weights.transforms()
        application.state.feature_model_ready = True
        logger.info(
            "Loaded ResNet18 feature extractor in %.1f ms",
            (time.perf_counter() - started) * 1000.0,
        )


def extract_resnet18_features(image: Image.Image) -> np.ndarray:
    load_feature_model(app)
    tensor = app.state.feature_transform(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        vector = app.state.feature_model(tensor).squeeze(0).cpu().numpy()
    return vector.reshape(1, -1)


@app.get("/health")
def health():
    model_loaded = is_classifier_loaded(app)
    feature_ready = bool(getattr(app.state, "feature_model_ready", False))
    weights_cached = are_feature_weights_cached()
    status = "ok" if (model_loaded and (feature_ready or weights_cached)) else "degraded"
    return {
        "status": status,
        "model_loaded": model_loaded,
        "feature_model_ready": feature_ready,
        "weights_cached": weights_cached,
        "model_version": getattr(app.state, "model_version", None),
    }


@app.get("/model")
def model_info():
    model_loaded = is_classifier_loaded(app)
    return {
        "model_version": getattr(app.state, "model_version", None),
        "model_type": getattr(app.state, "model_type", None),
        "model_status": "loaded" if model_loaded else "not_loaded",
        "feature_model_ready": bool(getattr(app.state, "feature_model_ready", False)),
        "weights_cached": are_feature_weights_cached(),
        "threshold": getattr(app.state, "threshold", None),
        "supported_formats": sorted(SUPPORTED_FORMATS),
        "limitations": [
            "Experimental visual model.",
            "No independent external test set is included.",
            "Confidence is not proof or certainty.",
        ],
    }


def decode_and_validate_image(
    payload: bytes,
    media_type: str,
    expected_formats: set[str],
) -> Image.Image:
    try:
        with Image.open(io.BytesIO(payload)) as image:
            detected_format = image.format
            width, height = image.size
            if detected_format not in SUPPORTED_FORMATS:
                logger.warning("Upload rejected: unsupported image_format=%s", detected_format)
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported image format. Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}.",
                )
            if detected_format not in expected_formats:
                logger.warning(
                    "Upload rejected: mime_mismatch media_type=%s detected_format=%s",
                    media_type,
                    detected_format,
                )
                raise HTTPException(
                    status_code=415,
                    detail="Image content does not match declared MIME type.",
                )
            if width <= 0 or height <= 0:
                logger.warning("Upload rejected: invalid dimensions %sx%s", width, height)
                raise HTTPException(status_code=400, detail="Corrupt or unsupported image.")
            if width * height > MAX_IMAGE_PIXELS:
                logger.warning("Upload rejected: pixel limit exceeded (%dx%d)", width, height)
                raise HTTPException(
                    status_code=413,
                    detail="Image dimensions exceed the maximum allowed pixel limit.",
                )
            image.verify()

        with Image.open(io.BytesIO(payload)) as image:
            return image.convert("RGB")
    except HTTPException:
        raise
    except Image.DecompressionBombError as error:
        logger.warning("Upload rejected: Pillow DecompressionBombError (%s)", type(error).__name__)
        raise HTTPException(
            status_code=413,
            detail="Image dimensions exceed the maximum allowed pixel limit.",
        ) from error
    except (UnidentifiedImageError, OSError, ValueError, EOFError, SyntaxError) as error:
        logger.warning("Upload rejected: corrupt or unreadable image (%s)", type(error).__name__)
        raise HTTPException(status_code=400, detail="Corrupt or unsupported image.") from error


def _decode_and_predict(
    payload: bytes,
    media_type: str,
    expected_formats: set[str],
) -> float:
    rgb = decode_and_validate_image(payload, media_type, expected_formats)
    try:
        features = extract_resnet18_features(rgb)
        return float(app.state.model.predict_proba(features)[0, 1])
    except Exception as error:
        logger.exception("Inference failed (%s)", type(error).__name__)
        raise HTTPException(status_code=503, detail="Model is not ready.") from error


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        if not is_classifier_loaded(app):
            logger.error("Prediction rejected: classifier model is not loaded")
            raise HTTPException(status_code=503, detail="Model is not ready.")

        media_type = normalize_content_type(file.content_type)
        expected_formats = MIME_TO_FORMATS.get(media_type)
        if expected_formats is None:
            logger.warning("Upload rejected: unsupported media_type=%s", media_type or "<empty>")
            raise HTTPException(
                status_code=415,
                detail=f"Unsupported media type. Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}.",
            )

        payload = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(payload) > MAX_UPLOAD_BYTES:
            logger.warning("Upload rejected: payload exceeded max_bytes=%d", MAX_UPLOAD_BYTES)
            raise HTTPException(status_code=413, detail="Maximum upload size is 15 MB.")
        if not payload:
            logger.warning("Upload rejected: empty payload (media_type=%s)", media_type)
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        probability = await run_in_threadpool(
            _decode_and_predict,
            payload,
            media_type,
            expected_formats,
        )

        predicted_class = "AI-generated" if probability >= app.state.threshold else "Real"

        return {
            "class": predicted_class,
            "confidence": probability if predicted_class == "AI-generated" else 1.0 - probability,
            "fake_probability": probability,
            "model_version": app.state.model_version,
            "model_type": app.state.model_type,
            "limitations": [
                "This is an experimental pretrained-ResNet feature baseline.",
                "Held-out TIGAS test accuracy was approximately 60.25 percent.",
                "No independently validated external test set is included.",
                "Do not use this result as sole evidence for identity, fraud, or criminal decisions.",
            ],
        }
    finally:
        await file.close()


FRONTEND_DIR = ROOT / "app" / "frontend"

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def frontend():
        index = FRONTEND_DIR / "index.html"
        if not index.is_file():
            raise HTTPException(status_code=404, detail="Frontend not found.")
        return FileResponse(index)
