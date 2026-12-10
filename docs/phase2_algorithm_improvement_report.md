# Phase 2 Algorithm Improvement Report

## Scope and method

Implemented a configurable ResNet18 partial fine-tuning runner that freezes
the pretrained backbone except `layer4`, trains `layer4` and a binary
classifier, selects checkpoints by validation ROC-AUC, and selects the
classification threshold on validation data. Each run writes a distinct
directory with its config, epoch history, selected checkpoint, validation
predictions, and metrics. The runner defaults to no test evaluation and
requires cached pretrained weights, preventing an implicit network download.

Experiment used seed 42, CPU, 128-pixel inputs, batch size 32, four CPU threads,
and up to three epochs. The existing generator-held-out manifest was used.
The runner checked train/validation generator-group and SHA256 separation.
No test data was loaded for this run.

## Verified result

| Candidate | Best epoch | Validation accuracy | Balanced accuracy | ROC-AUC | Threshold |
|---|---:|---:|---:|---:|---:|
| ResNet18 layer4 fine-tune, seed 42 | 3 | 0.5902 | 0.5904 | 0.6153 | 0.380 |
| Existing ResNet18 feature baseline, seed 42 | N/A | 0.6107 | 0.6107 | 0.6462 | 0.415 |

Validation ROC-AUC per epoch was 0.5784, 0.6123, and 0.6153. The existing
baseline remained better on validation metrics, so the fine-tuned model was
not selected and the application model artifact was not changed. The previous
historical partial fine-tuning report lists validation ROC-AUC 0.6568, but it
was produced by a different earlier script and should not be treated as an
identical rerun.

The feature baseline had already been evaluated on the historical test split,
and other previous experiments also used that split. No new test metrics are
claimed here. The candidate result is a single-seed, three-epoch experiment;
it does not establish generalization or justify deployment.

## Run artifacts

- Runner: `src/models/train_resnet18_partial_finetune.py`
- Three-epoch run: `reports/phase2_partial_finetune/20261209T175847Z_seed42/`
- Metrics: `reports/phase2_partial_finetune/20261209T175847Z_seed42/metrics.json`
- Epoch history: `reports/phase2_partial_finetune/20261209T175847Z_seed42/training_history.csv`

## Next step

Keep the current ResNet18 feature model. If fine-tuning is revisited, use a
pre-registered multi-seed validation protocol and compare against the existing
baseline on the same validation split before considering any retrospective
test evaluation.
