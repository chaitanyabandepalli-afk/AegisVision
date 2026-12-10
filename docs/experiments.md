# Experiments

## Reproducible HOG baseline

Run from the repository root:

```powershell
.venv\Scripts\python.exe src\models\train_reproducible_pipeline.py --model hog
```

The pipeline:

- Uses the group-held-out TIGAS manifest.
- Fits only on the train split.
- Selects a threshold on validation data only.
- Evaluates train, validation, and test.
- Reports three configured seeds.
- Saves a joblib bundle and predictions.

Outputs are written under `reports/reproducible_experiments/`.

## Robustness

```powershell
.venv\Scripts\python.exe src\models\evaluate_robustness.py
```

This applies JPEG recompression, resize, mild blur, crop, PNG conversion, and 128-pixel resolution variation to test images. It reports per-generator results, calibration bins, and bootstrap confidence intervals.

By default, robustness evaluates the selected ResNet18 feature pipeline:

```powershell
.venv\Scripts\python.exe src\models\evaluate_robustness.py
```

## Phase 2 partial fine-tuning candidate

Run a bounded CPU experiment without evaluating the held-out test split:

```powershell
.venv\Scripts\python.exe src\models\train_resnet18_partial_finetune.py --epochs 3 --patience 2 --batch-size 32 --image-size 128 --threads 4 --device cpu
```

The script checks train/validation generator-group and image-hash separation,
unfreezes only ResNet18 `layer4` and its binary classifier, selects the
checkpoint using validation ROC-AUC, and tunes the classification threshold on
validation data. Each run writes a separate directory under
`reports/phase2_partial_finetune/`. Test evaluation is opt-in with
`--evaluate-test`; results are retrospective because the project test split has
been used by earlier experiments.

The verified seed-42, three-epoch run reached validation accuracy 59.02%,
balanced accuracy 59.04%, and ROC-AUC 61.53% (best epoch 3). This did not beat
the existing ResNet18 feature baseline (validation balanced accuracy 61.07%,
ROC-AUC 64.62%), so it was not selected for the application. The test split was
not evaluated for this candidate.
