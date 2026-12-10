# Phase 3 Kaggle GPU Workflow

## Status

**Phase 3 Kaggle GPU training was executed on validation and the resulting candidate was NOT approved for production.** The candidate did not meet the predeclared `+0.01` absolute improvement gate on both validation ROC-AUC and validation balanced accuracy. The current FastAPI production model remains `aegisvision_resnet18_feature_v1` (`models/aegisvision_resnet18_feature_baseline.joblib`); no production checkpoint has been replaced, and `test_evaluated` remains `false`.

## Existing state reused

- Phase 2 report: `docs/phase2_algorithm_improvement_report.md`.
- Phase 2 candidate runner: `src/models/train_resnet18_partial_finetune.py`.
- Source preprocessing: `src/models/preprocess_group_experiment_images.py`.
- Experiment manifest:
  `data/manifests/aegisvision_group_experiment_preprocessed_manifest.csv`.
- Existing API loader and inference:
  `app/backend/main.py`.
- Existing baseline validation metrics: balanced accuracy 0.61068, ROC-AUC
  0.64622; validation threshold 0.415.
- Phase 2 partial fine-tuning validation metrics: balanced accuracy 0.59041,
  ROC-AUC 0.61530. It was rejected; test was not evaluated in that run.

The experiment manifest contains 4,999 successful rows:

| Split | Rows | Real (0) | Fake (1) |
|---|---:|---:|---:|
| Train | 2,752 | 1,379 | 1,373 |
| Validation | 1,125 | 564 | 561 |
| Test metadata | 1,122 | 557 | 565 |

The broader combined manifest has 5,999 rows (3,000 real / 2,999 fake) and
contains a conventional 5,699/150/150 split that is not used for this
generator-held-out experiment. The cleaned TIGAS manifest has 4,999 rows
(2,500 real / 2,499 fake). The generator experiment source manifest has 5,999
rows including 1,000 `excluded_original_legacy` rows; preprocessing selects
only the 4,999 train/validation/test TIGAS rows. The Kaggle package is built
from the resulting 4,999-row preprocessed manifest, not from all combined
images.

Generator groups and processed SHA256 hashes are disjoint across train,
validation, and test. The upload package deliberately contains only the 3,877
train and validation images. Test images are excluded; their split/group/hash
metadata remains in the manifest solely for leakage checks.

The included inputs use the project's existing preprocessing: orientation
correction, RGB conversion, centered `ImageOps.fit` to 256×256 with LANCZOS,
then JPEG quality 95 and no chroma subsampling. Kaggle runtime preprocessing
matches Phase 2: resize to 160×160, convert to tensor, and ImageNet mean/std
normalization.

## Kaggle preparation

Files created:

- `notebooks/aegisvision_phase3_kaggle_gpu.ipynb`
- `src/models/prepare_phase3_kaggle_dataset.py`
- `src/models/verify_phase3_candidate.py`

The archive builder validates every train/validation image against the
manifest's SHA256, Pillow readability, labels, split metadata, and cross-split
group/hash separation. It includes the locally cached pretrained ResNet18
weights so Kaggle does not need Internet access or a separate weight download.
The estimated uncompressed archive payload is about 203 MB; actual ZIP size
will vary. The builder refuses to overwrite an existing archive.

Created archive:

- Path: `C:\Users\CHAITANYA\Desktop\AegisVision_phase3_kaggle_dataset.zip`
- Size: 198,260,169 bytes
- SHA256: `FC73B1C6295C639BDDC68B7664983B929B5CCCE75FFFC6BB488F0133E243882B`
- Contents: 3,877 train/validation images, the experiment manifest, dataset
  metadata JSON, and `pretrained/resnet18-f37072fd.pth` (3,880 ZIP entries in
  total). The manifest contains 1,122 test metadata rows with blank image
  paths; no test image files are included.
- ZIP CRC check, every image's SHA256 and readability, expected dimensions and
  format, labels, split counts, group/hash isolation, and cached weight hash
  all passed verification.

From the repository root, first verify inputs:

```powershell
.\.venv\Scripts\python.exe src\models\prepare_phase3_kaggle_dataset.py --check-only
```

Then create the archive on the Desktop:

```powershell
.\.venv\Scripts\python.exe src\models\prepare_phase3_kaggle_dataset.py --output "$HOME\Desktop\AegisVision_phase3_kaggle_dataset.zip"
```

Archive layout:

```text
data/
  manifests/phase3_kaggle_manifest.csv
  processed/group_experiment_rgb/   # train and validation only
  phase3_dataset_metadata.json
pretrained/
  resnet18-f37072fd.pth
```

Do not upload `.venv`, `.git`, all of `data/`, raw datasets, unrelated reports,
API credentials, or the production model. Keep the Kaggle Dataset private and
confirm applicable dataset licenses before sharing it with anyone.

## Training and model selection

The notebook checks Python and ML-library versions, accelerator type and GPU
memory; uses deterministic seed 42; validates the manifest and image hashes;
trains a ResNet18 with only `layer4` and the binary classifier unfrozen; uses
AdamW, a validation-AUC plateau scheduler, early stopping, and CUDA mixed
precision when available. It saves the selected checkpoint, epoch history,
validation predictions, threshold, dependencies, inference latency, model
size, hardware, and configuration.

Selection is validation-only. The predeclared candidate gate requires both
ROC-AUC and balanced accuracy to improve by at least 0.01 absolute over the
existing baseline validation metrics. The notebook does not load test images
or calculate test metrics. A candidate that fails the gate may be downloaded
for inspection but must not be integrated.

## Kaggle website steps

1. Sign in to Kaggle and open **Datasets**, then choose **New Dataset**.
2. Upload `AegisVision_phase3_kaggle_dataset.zip`. Give it a clear name such
   as `aegisvision-phase3-tigas-groups`. Keep it **Private**; check the source
   dataset terms before sharing or publishing.
3. Open **Code** and create a new notebook. Use **File → Import Notebook** (or
   the equivalent notebook import action) to upload
   `notebooks\aegisvision_phase3_kaggle_gpu.ipynb`.
4. In the notebook, choose **Add Input**, find the private dataset you just
   created, and add it.
5. In **Settings**, set **Accelerator** to **GPU** (a T4/P100 or another
   available GPU is suitable). Internet can remain off because the archive
   contains pretrained weights.
6. Run the cells from top to bottom (or use **Run All**). Check that the first
   cell reports a GPU, that all integrity checks pass, and that training
   reaches the final metrics/export cell. If Kaggle reports no GPU, select the
   accelerator and restart the session before training.
7. In the final cell output, inspect `candidate_improves_baseline`. Download
   `aegisvision_phase3_candidate_export.zip` from the notebook's **Output**
   panel. Do not treat the checkpoint as selected if this value is false.
8. On Windows, put the downloaded ZIP at:
   `C:\Users\CHAITANYA\Documents\AegisVision\models\phase3_candidates\aegisvision_phase3_candidate_export.zip`.
   Create that folder if needed. Do not copy the candidate over the existing
   production model.
9. From the repository root, smoke-test the exported architecture and
   preprocessing:

   ```powershell
   .\.venv\Scripts\python.exe src\models\verify_phase3_candidate.py --export-zip models\phase3_candidates\aegisvision_phase3_candidate_export.zip
   ```

   This loads the checkpoint on one existing training image and reports
   whether the recorded validation metrics meet the improvement gate. It does
   not integrate or alter the production model.

Kaggle's exact button labels can change. If a menu is named differently, use
the corresponding dataset upload, notebook import, **Add Input**, and
accelerator controls; no localhost or ngrok connection is used.

## Integration status and limitations

The current API expects a joblib bundle containing the frozen ResNet18 feature
extractor's Logistic Regression pipeline. A Phase 3 checkpoint is a
fine-tuned torchvision ResNet18 state dictionary and is not API-compatible
with that bundle. No API loader changes are appropriate until a real Kaggle
checkpoint exists and demonstrates validation improvement. If it does,
integration requires a separate candidate adapter, local prediction and
preprocessing checks, regression tests, and an easy rollback to the existing
model artifact.

The baseline validation has been used repeatedly during prior experiments.
The Phase 3 split is generator-group-held-out, but it is still within TIGAS and
does not constitute independent external validation. The historical project
test split has already been used by prior project experiments; no pristine
one-time test claim is possible. External datasets remain unavailable or
unverified as documented in the project tracker.

## Phase 3 execution results and artifacts

Local candidate artifacts from the Phase 3 run are stored under `models/phase3_candidate/` (note: the saved directory uses `models/phase3_candidate/` and `aegisvision_phase3_resnet18.pt`, whereas `verify_phase3_candidate.py` expects an export ZIP named `aegisvision_phase3_candidate_export.zip` containing `aegisvision_phase3_candidate.pt`):

- Checkpoint: `models/phase3_candidate/aegisvision_phase3_resnet18.pt`
- Metadata: `models/phase3_candidate/metadata.json`
- Epoch history: `models/phase3_candidate/training_history.csv`
- Validation predictions: `models/phase3_candidate/validation_predictions.csv`

Recorded validation results (`ResNet18`, `image_size=160`, 5 epochs completed, `best_epoch=5`):

| Metric | Existing Baseline | Phase 3 Candidate | Delta | Meets `+0.01` Gate |
|---|---:|---:|---:|---|
| Validation ROC-AUC | `0.646218` | `0.655134` | `+0.008916` | No |
| Validation Balanced Accuracy | `0.610683` | `0.619235` (best at threshold `0.590`; `0.616841` at `0.5`) | `+0.008552` | No |

Because neither metric reached the required `+0.01` absolute improvement (`production_approved: false`, `test_evaluated: false`), the Phase 3 candidate was not promoted or integrated into the FastAPI backend.

## Verification performed locally

- Archive preflight passed: 3,877 train/validation images, zero test images,
  all manifest groups and hashes disjoint, pretrained weights found.
- Notebook JSON parsed and every Python code cell compiled.
- New Python helper scripts compiled.
- Phase 3 candidate training executed: 5 epochs recorded in
  `models/phase3_candidate/training_history.csv`; `test_evaluated: false`.
- Production approval and API integration: **rejected (`production_approved: false`); existing `aegisvision_resnet18_feature_v1` baseline retained**.

## Next phase

Keep the existing `aegisvision_resnet18_feature_v1` production baseline. Recover or acquire an independent external evaluation dataset and design a multi-seed validation protocol before considering any future model promotion.
