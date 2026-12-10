# Windows Setup

## Environment

```powershell
cd C:\Users\CHAITANYA\Documents\AegisVision
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-pinned.txt
python -m pip install -e .
```

If execution policy blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

## API and UI

```powershell
.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/`.

Unified CLI:

```powershell
.venv\Scripts\python.exe -m aegisvision.cli validate-dataset
.venv\Scripts\python.exe -m aegisvision.cli build-manifest
.venv\Scripts\python.exe -m aegisvision.cli train --model resnet18_feature --seeds 42 43 44
.venv\Scripts\python.exe -m aegisvision.cli robustness
.venv\Scripts\python.exe -m aegisvision.cli serve --host 127.0.0.1 --port 8000
.venv\Scripts\python.exe -m aegisvision.cli test
```

Health:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```
