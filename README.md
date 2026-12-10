# AegisVision — Explainable AI Image Forensics

## Overview
AegisVision is an AI image forensics project designed to investigate whether an image is authentic or AI-generated using image analysis, machine learning, deep learning, and forensic techniques.

The project aims to study residual noise patterns, image texture, frequency-domain characteristics, and learned visual representations to identify patterns that may help distinguish real images from AI-generated images.

It will also explore explainability, robustness, and generalization across different image generation models and image processing conditions.

## Problem Statement
AI-generated images are becoming increasingly realistic, making it difficult to distinguish synthetic images from authentic photographs through visual inspection alone.

Existing detection approaches may struggle with unseen generators, compression, resizing, and other transformations.

AegisVision aims to investigate a reproducible and explainable image detection pipeline while carefully evaluating its limitations.

## Objectives

- Build and maintain a documented image dataset.
- Implement image preprocessing and quality checks.
- Extract forensic residual, texture, and frequency-domain features.
- Develop and compare machine learning models.
- Investigate deep learning and feature fusion approaches.
- Evaluate models using reliable metrics and independent testing.
- Test generalization to previously unseen image generators.
- Investigate robustness against image transformations.
- Develop a web application for image analysis.
- Integrate a local LLM using Ollama to explain actual analysis results.
- Maintain reproducible experiments and documentation.

## Implemented Technologies

- Python
- OpenCV
- NumPy
- SciPy
- scikit-image
- scikit-learn
- joblib
- PyTorch & torchvision
- FastAPI & Uvicorn
- HTML, CSS, and JavaScript (`app/frontend/`)
- Git and GitHub

## Planned / Unimplemented Technologies

- React and Tailwind CSS (frontend is currently vanilla HTML/CSS/JavaScript)
- Ollama (local LLM result-explanation assistant is not yet implemented)

## Project Status
Dataset integrity, generator-held-out experiments, robustness evaluation, and a CPU-safe FastAPI UI are implemented in the repository.

The active production model uses pretrained ResNet18 features with a standardized logistic classifier (`aegisvision_resnet18_feature_v1`). The held-out TIGAS test result is approximately 60.25% accuracy and 64.94% ROC-AUC. It is not a claim of real-world detector reliability. Subsequent Phase 2 CPU partial fine-tuning and Phase 3 Kaggle fine-tuning (`models/phase3_candidate/`) did not meet promotion criteria against the baseline and were not approved for production. See [final project status](/reports/final_project_status.md), [Phase 3 report](/docs/phase3_kaggle_gpu_report.md), and [limitations](/docs/limitations.md).

## Unified commands

```powershell
.venv\Scripts\python.exe -m aegisvision.cli validate-dataset
.venv\Scripts\python.exe -m aegisvision.cli build-manifest
.venv\Scripts\python.exe -m aegisvision.cli train --model resnet18_feature --seeds 42 43 44
.venv\Scripts\python.exe -m aegisvision.cli robustness
.venv\Scripts\python.exe -m aegisvision.cli serve --host 127.0.0.1 --port 8000
.venv\Scripts\python.exe -m aegisvision.cli test
```

For setup, architecture, data, experiments, API, and troubleshooting, see [setup](/docs/setup_windows.md), [architecture](/docs/architecture.md), [dataset](/docs/dataset.md), [experiments](/docs/experiments.md), [limitations](/docs/limitations.md), and [troubleshooting](/docs/troubleshooting.md).

## Responsible Use
AegisVision is an experimental research project.

Its predictions should not be treated as definitive proof that an image is real or AI-generated. Results will depend on the dataset, model, image quality, and testing conditions.

The project aims to report uncertainty, limitations, and experimental results honestly.

## Repository Structure

```
AegisVision/
├── configs/
├── data/
├── notebooks/
├── src/
├── training/
├── experiments/
├── models/
├── app/
├── tests/
├── docs/
└── reports/
```

## Future Work

- Dataset development
- Forensic feature extraction
- Baseline machine learning models
- Deep learning experiments
- Hybrid detection approaches
- Robustness evaluation
- Explainability
- Backend and frontend development
- Local AI assistant integration
- Testing and documentation

## Author
Chaitanya

## License
License will be decided after reviewing dataset sources, project dependencies, and distribution requirements.
