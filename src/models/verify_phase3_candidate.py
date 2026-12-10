from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import torch
from PIL import Image
from torchvision import models, transforms


ROOT = Path(__file__).resolve().parents[2]
BASELINE_BALANCED_ACCURACY = 0.6106828611521977
BASELINE_ROC_AUC = 0.6462181261930948
MINIMUM_ABSOLUTE_GAIN = 0.01


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Safely smoke-test a downloaded Phase 3 Kaggle candidate without integrating it."
    )
    parser.add_argument("--export-zip", type=Path, required=True)
    parser.add_argument(
        "--smoke-image",
        type=Path,
        default=ROOT
        / "data"
        / "processed"
        / "group_experiment_rgb"
        / "TIGAS_00000.jpg",
    )
    args = parser.parse_args()
    export_path = args.export_zip if args.export_zip.is_absolute() else ROOT / args.export_zip
    image_path = args.smoke_image if args.smoke_image.is_absolute() else ROOT / args.smoke_image
    if not export_path.is_file():
        raise FileNotFoundError(f"Candidate export archive does not exist: {export_path}")
    if not image_path.is_file():
        raise FileNotFoundError(f"Smoke-test image does not exist: {image_path}")

    with zipfile.ZipFile(export_path) as archive:
        names = set(archive.namelist())
        required = {
            "aegisvision_phase3_candidate.pt",
            "metadata.json",
            "training_history.csv",
            "validation_predictions.csv",
        }
        missing = required.difference(names)
        if missing:
            raise ValueError(f"Candidate archive is missing files: {sorted(missing)}")
        metadata = json.loads(archive.read("metadata.json"))
        if metadata.get("test_evaluated") is not False:
            raise ValueError("Candidate metadata does not confirm test_evaluated=false.")
        metrics = metadata.get("validation_metrics", {})
        baseline = metadata.get("baseline_validation", {})
        meets_improvement_gate = (
            metrics.get("balanced_accuracy", 0) >= (
            baseline.get("balanced_accuracy", BASELINE_BALANCED_ACCURACY)
            + MINIMUM_ABSOLUTE_GAIN
            )
            and metrics.get("roc_auc", 0) >= (
            baseline.get("roc_auc", BASELINE_ROC_AUC) + MINIMUM_ABSOLUTE_GAIN
            )
        )
        if bool(metadata.get("candidate_improves_baseline")) != meets_improvement_gate:
            raise ValueError("Candidate improvement flag does not match the recorded validation metrics.")
        if metadata.get("label_mapping") != {"0": "Real", "1": "AI-generated"}:
            raise ValueError("Candidate label mapping is missing or incompatible.")

        model = models.resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 2)
        state_dict = torch.load(
            io.BytesIO(archive.read("aegisvision_phase3_candidate.pt")),
            map_location="cpu",
            weights_only=True,
        )
        model.load_state_dict(state_dict, strict=True)
        model.eval()

    size = int(metadata.get("image_size", 0))
    if size < 32:
        raise ValueError("Candidate image size metadata is invalid.")
    transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225],
            ),
        ]
    )
    with Image.open(image_path) as image:
        tensor = transform(image.convert("RGB")).unsqueeze(0)
    with torch.inference_mode():
        probability = float(torch.softmax(model(tensor), dim=1)[0, 1])
    if not 0 <= probability <= 1:
        raise RuntimeError(f"Invalid fake probability from candidate: {probability}")

    print(
        json.dumps(
            {
                "status": "candidate_archive_valid_and_smoke_test_passed",
                "model_id": metadata.get("model_id"),
                "validation_metrics": metrics,
                "meets_improvement_gate": meets_improvement_gate,
                "smoke_image": str(image_path),
                "fake_probability": probability,
                "test_evaluated": False,
                "integrated": False,
                "note": "The production API remains on the existing baseline; loading successfully does not imply the candidate should be integrated.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
