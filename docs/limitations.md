# Limitations

## Dataset limitations

- The original 1,000-image dataset has a severe square/non-square metadata shortcut.
- Metadata-only models exploit dimensions and format rather than provenance-independent forensic artifacts.
- TIGAS group isolation separates generator families but does not prove independence from source and preprocessing distributions.
- GenImage is not a valid external test set yet: only 1,079 real-world image entries were readable and no valid fake entries were found.
- Community Forensics and WildFake are not verified as available.

## Evaluation limitations

- HOG and raw pixel held-out performance is near chance.
- Pretrained ResNet18 features achieved approximately 60.25% held-out accuracy and 64.94% ROC-AUC.
- ResNet feature and fine-tuning results are modest and require repeated-seed confirmation.
- No external independent test set is included in the HOG conclusion.
- Bootstrap confidence intervals estimate sampling uncertainty; they do not quantify distribution shift.
- Test data must not be used to select hyperparameters or thresholds.

## Usage limitations

- Predictions are experimental and should not be used alone for identity, fraud, law enforcement, moderation, or legal decisions.
- Confidence is a model probability, not proof of authenticity or probability of malicious intent.

## Explainability limitation

A Grad-CAM implementation was not added because the selected application model is pretrained ResNet18 features followed by a separate logistic classifier rather than an end-to-end CAM-compatible classifier. An added heatmap could not be presented as a direct explanation of the logistic decision without an additional calibrated attribution method.
