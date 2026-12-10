# Architecture

## Components

- `src/aegisvision/`: reusable dataset, metrics, and robustness utilities.
- `src/models/`: data-audit and experiment scripts.
- `configs/`: machine-readable experiment configuration.
- `data/manifests/`: source manifests and generated integrity manifests.
- `reports/reproducible_experiments/`: metric, prediction, and robustness artifacts.
- `app/backend/main.py`: FastAPI model serving.
- `app/frontend/`: HTML, CSS, and JavaScript upload interface.
- `tests/`: dataset, transformation, and API tests.

## Inference flow

1. The FastAPI `lifespan` loads `models/aegisvision_resnet18_feature_baseline.joblib` (`aegisvision_resnet18_feature_v1`, validation-selected threshold `0.415`).
2. `POST /predict` validates the MIME type (`image/*`), upload size (`<= 15 MB`), non-empty payload, Pillow `image.verify()`, RGB conversion, and supported format (`BMP`, `JPEG`, `PNG`, `TIFF`, `WEBP`).
3. On the first `/predict` request, `load_feature_model()` lazy-loads ImageNet-pretrained ResNet18 (`ResNet18_Weights.DEFAULT` with `fc = Identity()`).
4. `weights.transforms()` preprocesses the RGB image and extracts a 512-dimensional embedding under `torch.inference_mode()`.
5. The standardized `LogisticRegression` pipeline outputs an AI-generated probability (`fake_probability`).
6. The validation-selected threshold (`0.415`) maps probabilities `>= threshold` to `"AI-generated"` and `< threshold` to `"Real"`.
7. The API returns the predicted class, predicted-class confidence, `fake_probability`, model metadata, and explicit limitations.

The vanilla HTML, CSS, and JavaScript frontend (`app/frontend/`) calls `/model` and `/predict` and displays the response without reinterpreting model confidence.
