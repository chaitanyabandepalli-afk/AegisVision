from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import transforms

from models.evaluate_external_dataset import (
    DEFAULT_MODEL_PATH,
    evaluate_external_manifest,
)


class _DummyFeatureModel(torch.nn.Module):
    """Lightweight deterministic 512-d feature extractor for isolated manifest tests."""

    def forward(self, batch: torch.Tensor) -> torch.Tensor:
        # Map RGB channel means into deterministic 512-d feature vectors without downloading weights
        means = batch.mean(dim=(2, 3))
        repeated = means.repeat(1, 171)[:, :512]
        return repeated


_DUMMY_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
    ]
)


def _create_manifest(tmp_path: Path, rows: list[dict]) -> Path:
    manifest_path = tmp_path / "external_manifest.csv"
    pd.DataFrame(rows).to_csv(manifest_path, index=False)
    return manifest_path


def _save_sample_image(path: Path, color: tuple[int, int, int]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path, format="PNG")
    return path


def test_external_evaluator_real_only_manifest(tmp_path: Path):
    img1 = _save_sample_image(tmp_path / "real1.png", (10, 20, 30))
    img2 = _save_sample_image(tmp_path / "real2.png", (200, 210, 220))
    manifest = _create_manifest(
        tmp_path,
        [
            {"image_id": "r1", "file_path": str(img1), "label": 0},
            {"image_id": "r2", "file_path": str(img2), "label": 0},
        ],
    )

    report = evaluate_external_manifest(
        manifest,
        model_path=DEFAULT_MODEL_PATH,
        check_project_overlap=False,
        include_robustness=False,
        project_root=tmp_path,
        feature_model=_DummyFeatureModel(),
        transform=_DUMMY_TRANSFORM,
    )

    orig = report["original_evaluation"]
    assert report["threshold"] == 0.4149999999999999
    assert report["dataset_status"] == "partial_single_class_real_only_blocked_for_fake_recall"
    assert orig["dataset_class_mode"] == "real_only"
    assert orig["real_count"] == 2
    assert orig["fake_count"] == 0
    assert orig["specificity_real_recall"] is not None
    assert orig["false_positive_rate"] is not None
    assert orig["true_negatives_real_correct"] + orig["false_positives_real_flagged_as_ai"] == 2
    assert orig["roc_auc"] is None
    assert orig["recall_fake"] is None
    assert orig["precision_fake"] is None
    assert orig["f1_fake"] is None
    assert orig["balanced_accuracy"] is None


def test_external_evaluator_fake_only_manifest(tmp_path: Path):
    img1 = _save_sample_image(tmp_path / "fake1.png", (50, 60, 70))
    img2 = _save_sample_image(tmp_path / "fake2.png", (150, 160, 170))
    manifest = _create_manifest(
        tmp_path,
        [
            {"image_id": "f1", "file_path": str(img1), "label": 1},
            {"image_id": "f2", "file_path": str(img2), "label": 1},
        ],
    )

    report = evaluate_external_manifest(
        manifest,
        model_path=DEFAULT_MODEL_PATH,
        check_project_overlap=False,
        include_robustness=False,
        project_root=tmp_path,
        feature_model=_DummyFeatureModel(),
        transform=_DUMMY_TRANSFORM,
    )

    orig = report["original_evaluation"]
    assert report["dataset_status"] == "partial_single_class_fake_only_blocked_for_specificity"
    assert orig["dataset_class_mode"] == "fake_only"
    assert orig["real_count"] == 0
    assert orig["fake_count"] == 2
    assert orig["recall_fake"] is not None
    assert orig["false_negative_rate"] is not None
    assert orig["true_positives"] + orig["false_negatives"] == 2
    assert orig["specificity_real_recall"] is None
    assert orig["false_positive_rate"] is None
    assert orig["roc_auc"] is None
    assert orig["balanced_accuracy"] is None


def test_external_evaluator_two_class_manifest(tmp_path: Path):
    real_img = _save_sample_image(tmp_path / "real.png", (20, 30, 40))
    fake_img = _save_sample_image(tmp_path / "fake.png", (210, 220, 230))
    manifest = _create_manifest(
        tmp_path,
        [
            {"image_id": "r1", "file_path": str(real_img), "label": 0},
            {"image_id": "f1", "file_path": str(fake_img), "label": 1},
        ],
    )

    report = evaluate_external_manifest(
        manifest,
        model_path=DEFAULT_MODEL_PATH,
        check_project_overlap=False,
        include_robustness=False,
        project_root=tmp_path,
        feature_model=_DummyFeatureModel(),
        transform=_DUMMY_TRANSFORM,
    )

    orig = report["original_evaluation"]
    assert report["dataset_status"] == "two_class_external_evaluation"
    assert orig["dataset_class_mode"] == "two_class"
    assert orig["real_count"] == 1
    assert orig["fake_count"] == 1
    assert orig["roc_auc"] is not None
    assert orig["balanced_accuracy"] is not None
    assert orig["recall_fake"] is not None
    assert orig["precision_fake"] is not None
    assert orig["f1_fake"] is not None
    assert orig["specificity_real_recall"] is not None
    assert orig["false_positive_rate"] is not None
    assert orig["false_negative_rate"] is not None
    assert orig["uncomputable_metrics_reason"] is None


@pytest.mark.parametrize("bad_label", [2, -1, "real", "fake", np.nan, 0.5])
def test_external_evaluator_rejects_invalid_label(tmp_path: Path, bad_label):
    img = _save_sample_image(tmp_path / "sample.png", (100, 100, 100))
    manifest = _create_manifest(
        tmp_path,
        [{"image_id": "x1", "file_path": str(img), "label": bad_label}],
    )

    with pytest.raises(ValueError, match="Invalid label value"):
        evaluate_external_manifest(
            manifest,
            model_path=DEFAULT_MODEL_PATH,
            check_project_overlap=False,
            include_robustness=False,
            project_root=tmp_path,
            feature_model=_DummyFeatureModel(),
            transform=_DUMMY_TRANSFORM,
        )


def test_external_evaluator_rejects_missing_and_zero_byte_images(tmp_path: Path):
    missing_manifest = _create_manifest(
        tmp_path,
        [{"image_id": "m1", "file_path": "does_not_exist.png", "label": 0}],
    )
    with pytest.raises(FileNotFoundError, match="not found"):
        evaluate_external_manifest(
            missing_manifest,
            model_path=DEFAULT_MODEL_PATH,
            check_project_overlap=False,
            include_robustness=False,
            project_root=tmp_path,
            feature_model=_DummyFeatureModel(),
            transform=_DUMMY_TRANSFORM,
        )

    zero_path = tmp_path / "zero.png"
    zero_path.write_bytes(b"")
    zero_manifest = _create_manifest(
        tmp_path,
        [{"image_id": "z1", "file_path": str(zero_path), "label": 0}],
    )
    with pytest.raises(ValueError, match="zero-byte"):
        evaluate_external_manifest(
            zero_manifest,
            model_path=DEFAULT_MODEL_PATH,
            check_project_overlap=False,
            include_robustness=False,
            project_root=tmp_path,
            feature_model=_DummyFeatureModel(),
            transform=_DUMMY_TRANSFORM,
        )
