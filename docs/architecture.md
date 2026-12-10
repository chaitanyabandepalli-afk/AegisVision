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

1. The FastAPI lifespan loads the HOG pipeline once.
2. The upload endpoint verifies the image with Pillow.
3. The image is converted to grayscale and resized to 128 by 128.
4. HOG features are extracted.
5. The classifier outputs an AI-generated probability.
6. A validation-selected threshold maps the probability to a class.
7. The API returns the class, probability, model version, and explicit limitations.

The frontend calls `/predict` and displays the response. The frontend does not calculate or reinterpret model confidence.
