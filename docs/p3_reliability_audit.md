# P3 — Reliability, Testing & Observability Audit

## 1. Scope and Methodology

Audited the serving application, core Python package, test suite, and dependency configuration without modifying the active production model (`aegisvision_resnet18_feature_v1`, threshold `0.415`), preprocessing, datasets, or metrics:

- Backend API: [app/backend/main.py](file:///c:/Users/CHAITANYA/Documents/AegisVision/app/backend/main.py)
- Frontend UI: [app/frontend/index.html](file:///c:/Users/CHAITANYA/Documents/AegisVision/app/frontend/index.html), [app/frontend/app.js](file:///c:/Users/CHAITANYA/Documents/AegisVision/app/frontend/app.js), [app/frontend/styles.css](file:///c:/Users/CHAITANYA/Documents/AegisVision/app/frontend/styles.css)
- Core utilities: [src/aegisvision/](file:///c:/Users/CHAITANYA/Documents/AegisVision/src/aegisvision/__init__.py) (`cli.py`, `dataset.py`, `metrics.py`, `robustness.py`)
- Test suite: [tests/](file:///c:/Users/CHAITANYA/Documents/AegisVision/tests/test_api.py)
- Dependency declarations: [pyproject.toml](file:///c:/Users/CHAITANYA/Documents/AegisVision/pyproject.toml), [requirements.txt](file:///c:/Users/CHAITANYA/Documents/AegisVision/requirements.txt), [requirements-dev.txt](file:///c:/Users/CHAITANYA/Documents/AegisVision/requirements-dev.txt), [requirements-pinned.txt](file:///c:/Users/CHAITANYA/Documents/AegisVision/requirements-pinned.txt)

---

## 2. Verified Findings & Scoped Remediations

### A. Server-Side Logging & Observability (`app/backend/main.py`)
- **Finding**: `app/backend/main.py` previously had zero `logging` calls. Cache-check failures (`are_feature_weights_cached()`), lazy ResNet18 initialization timing, upload rejections (`400`/`413`/`415`), and `503` inference exceptions were silently swallowed without server-side diagnostics.
- **Remediation implemented**: Added `logger = logging.getLogger("aegisvision.api")` logging:
  - `INFO`: lifespan startup (`model_version`, `threshold`, `weights_cached`), shutdown, and lazy ResNet18 load latency in milliseconds.
  - `WARNING`: upload validation failures (normalized MIME type, detected format, pixel dimensions, or exception class name — never raw image bytes or sensitive payload content) and weight-cache check exceptions.
  - `ERROR` (`logger.exception`): classifier unavailability or inference/backbone load exceptions before returning sanitized HTTP `503` (`"Model is not ready."`).

### B. Frontend Async Race Conditions & Keyboard Accessibility (`app/frontend/app.js`, `app/frontend/styles.css`)
- **Findings**:
  1. Clicking Reset or changing the selected file while `fetch("/predict")` was in-flight did not abort the pending request, allowing a late response or `finally` block to re-enable `Analyze image` (`analyzeButton.disabled = false`) while `selectedFile` was `null`.
  2. Rejecting an invalid replacement file in `setSelectedFile()` displayed an error while leaving the previously selected file and preview active.
  3. Because `#image` in [app/frontend/styles.css](file:///c:/Users/CHAITANYA/Documents/AegisVision/app/frontend/styles.css) is visually hidden (`opacity: 0; width: 1px; height: 1px`), keyboard Tab focus onto the file picker had no visible focus outline.
- **Remediations implemented**:
  - Added `AbortController` (`activeRequestController` / `abortActiveRequest()`) so Reset, replacement selection, and `beforeunload` cancel active requests and ignore `AbortError` cleanly.
  - Added `clearSelection()` and guarded button restoration inside `if (activeRequestController === controller)` with `analyzeButton.disabled = !selectedFile`.
  - Added `:focus-visible` outline rules in [app/frontend/styles.css](file:///c:/Users/CHAITANYA/Documents/AegisVision/app/frontend/styles.css) for `.drop-zone:has(#image:focus-visible) .file-button` and `button:focus-visible`.

### C. Model & Request Concurrency Reliability (`app/backend/main.py`)
- **Verified controls**:
  - `FEATURE_MODEL_LOCK` (`threading.Lock()`) protects double-checked lazy initialization in `load_feature_model()`.
  - `/health` and `/model` inspect `is_classifier_loaded(app)` (`is not None`) and filesystem-only `are_feature_weights_cached()` without triggering ResNet18 downloads or initialization.
  - `UploadFile` is closed in `finally: await file.close()`.
- **Verified via tests**: Concurrent 4-thread `/predict` requests trigger ResNet18 initialization once and return deterministic identical predictions.

### D. Test Coverage Gaps (`tests/`)
- **Findings**:
  - `tests/test_api.py` did not test all 5 supported image formats (`PNG`, `JPEG`, `BMP`, `TIFF`, `WEBP`), color modes (`RGBA`, `L`, `P`), MIME parameter stripping, malformed multipart (`422`), inference/load `503` sanitization & logging, concurrent `/predict`, or localhost dev port CORS (`http://localhost:3000`).
  - `src/aegisvision/metrics.py`, `src/aegisvision/cli.py`, `bootstrap_binary_metrics`, `resolve_image_path`, and `supported_image_files` lacked unit tests.
- **Remediation implemented**: Expanded [tests/test_api.py](file:///c:/Users/CHAITANYA/Documents/AegisVision/tests/test_api.py), [tests/test_dataset.py](file:///c:/Users/CHAITANYA/Documents/AegisVision/tests/test_dataset.py), [tests/test_robustness.py](file:///c:/Users/CHAITANYA/Documents/AegisVision/tests/test_robustness.py), and added [tests/test_metrics_and_cli.py](file:///c:/Users/CHAITANYA/Documents/AegisVision/tests/test_metrics_and_cli.py).

---

## 3. CPU Performance & Memory Verification

Measured in `.venv` (`torch 2.15.0+cpu`, `cuda: False`, `Windows-11-10.0.26300-SP0`, `16` logical CPUs) using `fastapi.testclient.TestClient(app)` and `psutil` on a synthetic `256x256` RGB PNG:

| Measurement | Observed Value |
|---|---:|
| Lifespan startup (`joblib.load` of classifier bundle) | `4003.86 ms` |
| First `POST /predict` (includes lazy cached ResNet18 init) | `442.01 ms` |
| Warm `POST /predict` mean latency (10 iterations) | `47.05 ms` |
| Warm `POST /predict` median latency (10 iterations) | `46.78 ms` |
| Warm `POST /predict` p95 latency (10 iterations) | `49.81 ms` |
| Process RSS after Python/module imports | `301.5 MB` |
| Process RSS after FastAPI lifespan startup | `405.3 MB` |
| Process RSS after ResNet18 init + first `/predict` | `506.5 MB` |
| Process RSS after 10 warm `/predict` requests | `507.4 MB` |

**Methodology & Limitations**: Measured in-process via `TestClient` with cached local ResNet18 weights (`resnet18-f37072fd.pth`) and a single CPU machine. Real network/uvicorn HTTP overhead, cold network weight downloads, and multi-megapixel JPEG decoding latency are not included in the warm `256x256` PNG benchmark.

---

## 4. Deployment & Dependency Reliability Assessment

- **Dependencies**: `pip check` reports `No broken requirements found.`; `requirements.txt`, `requirements-dev.txt`, and `requirements-pinned.txt` are consistent with `.venv`. Note that `.venv` links to an external base Python (`C:\Users\CHAITANYA\AppData\Local\WorkshopPython312\python.exe`), and `pyproject.toml` still leaves `[project] dependencies` implicit via `requirements*.txt`.
- **Remaining deployment limitations** (application is suitable for local research demos, **not** hardened multi-tenant production):
  - No authentication, API keys, or rate limiting.
  - Multipart request body buffering occurs in Starlette before `predict()` checks `MAX_UPLOAD_BYTES + 1`; an external reverse proxy should enforce request body caps if exposed beyond loopback.
  - First `/predict` on a host without cached `resnet18-f37072fd.pth` weights attempts an outbound PyTorch Hub download (or returns `503` if offline).
  - No headless browser (Playwright/Selenium) E2E test suite exists to execute `app/frontend/app.js` interactively inside a live DOM engine.
