# Troubleshooting

## Import errors

Install the project and dependencies into the project virtual environment:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements-pinned.txt
.venv\Scripts\python.exe -m pip install -e .
```

## Model missing

Train the selected model before starting the API:

```powershell
.venv\Scripts\python.exe -m aegisvision.cli train --model resnet18_feature --seeds 42 43 44
```

The API requires `models/aegisvision_resnet18_feature_baseline.joblib`.

## Port already in use

Start on another port:

```powershell
.venv\Scripts\python.exe -m aegisvision.cli serve --host 127.0.0.1 --port 8001
```

## Upload rejected

- Supported formats: PNG, JPEG, BMP, TIFF, and WebP.
- Maximum size: 15 MB.
- The API rejects empty, corrupt, text, and oversized files.

## Slow first startup

The first torchvision model load downloads pretrained weights if they are not already cached. No external model download is required after successful weight caching.

## Test collection triggers network access

Use the maintained suite:

```powershell
.venv\Scripts\python.exe -m pytest -q tests
```

The root-wide legacy `src/data/test_*` scripts are network probes rather than isolated unit tests and are intentionally outside the maintained test suite.

## External GenImage images

Many existing external entries are zero bytes. Run the external audit without assuming those files are usable:

```powershell
.venv\Scripts\python.exe src\models\audit_phase3_external_datasets.py
```
