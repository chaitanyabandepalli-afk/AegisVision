from __future__ import annotations

import io
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from torchvision import models


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

MODEL_PATH = ROOT / "models" / "aegisvision_resnet18_feature_baseline.joblib"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
SUPPORTED_FORMATS = {"PNG", "JPEG", "BMP", "TIFF", "WEBP"}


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
    yield
    application.state.model = None
    application.state.feature_model = None


app = FastAPI(
    title="AegisVision Inference API",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

def load_feature_model(application: FastAPI) -> None:
    if application.state.feature_model_ready:
        return

    weights = models.ResNet18_Weights.DEFAULT
    feature_model = models.resnet18(weights=weights)
    feature_model.fc = torch.nn.Identity()
    feature_model.eval()
    application.state.feature_model = feature_model
    application.state.feature_transform = weights.transforms()
    application.state.feature_model_ready = True


def extract_resnet18_features(image: Image.Image) -> np.ndarray:
    load_feature_model(app)
    tensor = app.state.feature_transform(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        vector = app.state.feature_model(tensor).squeeze(0).cpu().numpy()
    return vector.reshape(1, -1)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": hasattr(app.state, "model"),
        "model_version": getattr(app.state, "model_version", None),
    }


@app.get("/model")
def model_info():
    return {
        "model_version": getattr(app.state, "model_version", None),
        "model_type": getattr(app.state, "model_type", None),
        "model_status": "loaded" if hasattr(app.state, "model") else "not_loaded",
        "threshold": getattr(app.state, "threshold", None),
        "supported_formats": sorted(SUPPORTED_FORMATS),
        "limitations": [
            "Experimental visual model.",
            "No independent external test set is included.",
            "Confidence is not proof or certainty.",
        ],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    content_type = file.content_type or ""
    if not content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload an image file.")

    payload = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(payload) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum upload size is 15 MB.")
    if not payload:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.verify()
        with Image.open(io.BytesIO(payload)) as image:
            rgb = image.convert("RGB")
            if image.format not in SUPPORTED_FORMATS:
                raise HTTPException(
                    status_code=415,
                    detail=f"Unsupported image format. Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}.",
                )
            features = extract_resnet18_features(rgb)
    except (UnidentifiedImageError, OSError) as error:
        raise HTTPException(status_code=400, detail="Corrupt or unsupported image.") from error

    probability = float(app.state.model.predict_proba(features)[0, 1])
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


FRONTEND_DIR = ROOT / "app" / "frontend"

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def frontend():
        index = FRONTEND_DIR / "index.html"
        if not index.is_file():
            raise HTTPException(status_code=404, detail="Frontend not found.")
        return FileResponse(index)
