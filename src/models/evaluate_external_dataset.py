from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import models


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aegisvision.metrics import evaluate_binary
from aegisvision.robustness import transform_image


DEFAULT_EXTERNAL_MANIFEST = ROOT / "data" / "manifests" / "phase3_external_dataset_manifest.csv"
DEFAULT_EXTERNAL_AUDIT = ROOT / "reports" / "phase3a_external_dataset_audit.csv"
DEFAULT_UNIFIED_MANIFEST = ROOT / "data" / "manifests" / "aegisvision_unified_manifest.csv"
DEFAULT_COMBINED_MANIFEST = ROOT / "data" / "manifests" / "aegisvision_combined_hashed_manifest.csv"
DEFAULT_PREP_MANIFEST = ROOT / "data" / "manifests" / "aegisvision_group_experiment_preprocessed_manifest.csv"
DEFAULT_MODEL_PATH = ROOT / "models" / "aegisvision_resnet18_feature_baseline.joblib"
DEFAULT_OUTPUT = ROOT / "reports" / "p4_external_evaluation_metrics.json"

ROBUSTNESS_TRANSFORMS = [
    "original",
    "jpeg_q75",
    "resize_0_75",
    "mild_blur",
    "center_crop_90",
    "png_conversion",
    "resolution_128",
]


def resolve_path(value: object, project_root: Path = ROOT) -> Path:
    path = Path(str(value).strip())
    return path if path.is_absolute() else project_root / path


def parse_strict_binary_label(value: object) -> int:
    if value is None or pd.isna(value) or isinstance(value, bool):
        raise ValueError(f"Invalid label value: {value!r}; expected strictly 0 or 1.")
    if isinstance(value, (int, np.integer)):
        numeric = int(value)
        if numeric in (0, 1):
            return numeric
        raise ValueError(f"Invalid label value: {value!r}; expected strictly 0 or 1.")
    if isinstance(value, (float, np.floating)):
        if np.isfinite(value) and value in (0.0, 1.0):
            return int(value)
        raise ValueError(f"Invalid label value: {value!r}; expected strictly 0 or 1.")
    if isinstance(value, str):
        stripped = value.strip()
        if stripped in {"0", "1"}:
            return int(stripped)
    raise ValueError(f"Invalid label value: {value!r}; expected strictly 0 or 1.")


def load_and_validate_external_manifest(
    manifest_path: Path,
    project_root: Path = ROOT,
) -> tuple[pd.DataFrame, list[Image.Image]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"External manifest does not exist: {manifest_path}")

    frame = pd.read_csv(manifest_path)
    required_columns = {"image_id", "file_path", "label"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"External manifest is missing required columns: {sorted(missing_columns)}")
    if frame.empty:
        raise ValueError("External manifest is empty.")
    if frame["image_id"].isna().any() or frame["file_path"].isna().any():
        raise ValueError("External manifest contains missing image_id or file_path values.")

    validated_labels: list[int] = []
    images: list[Image.Image] = []
    widths: list[int] = []
    heights: list[int] = []
    formats: list[str] = []
    modes: list[str] = []
    file_sizes: list[int] = []

    for row in frame.itertuples():
        validated_labels.append(parse_strict_binary_label(row.label))
        image_path = resolve_path(row.file_path, project_root=project_root)
        if not image_path.is_file():
            raise FileNotFoundError(f"External image file not found: {image_path}")
        size_bytes = image_path.stat().st_size
        if size_bytes <= 0:
            raise ValueError(f"External image file is zero-byte: {image_path}")

        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                width, height = image.size
                image_format = image.format or "UNKNOWN"
                image_mode = image.mode
                rgb = image.convert("RGB")
        except Exception as error:
            raise ValueError(f"Corrupt or unreadable external image: {image_path}") from error

        images.append(rgb)
        widths.append(int(width))
        heights.append(int(height))
        formats.append(str(image_format))
        modes.append(str(image_mode))
        file_sizes.append(int(size_bytes))

    validated = frame.copy()
    validated["label"] = validated_labels
    validated["actual_width"] = widths
    validated["actual_height"] = heights
    validated["actual_format"] = formats
    validated["actual_mode"] = modes
    validated["actual_file_size_bytes"] = file_sizes
    return validated, images


def calculate_phash(image_path: Path) -> int:
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Cannot read image for pHash: {image_path}")
    resized = cv2.resize(image, (32, 32))
    dct = cv2.dct(np.float32(resized))
    low_freq = dct[:8, :8].flatten()[1:]
    median_val = np.median(low_freq)
    bits = low_freq > median_val
    value = 0
    for idx, bit in enumerate(bits):
        if bit:
            value |= 1 << idx
    return int(value)


def run_independence_checks(
    ext_df: pd.DataFrame,
    unified_df: pd.DataFrame,
    combined_df: pd.DataFrame,
    prep_df: pd.DataFrame,
    project_root: Path = ROOT,
) -> dict:
    ext_hashes = set(ext_df["sha256"].dropna().astype(str)) if "sha256" in ext_df.columns else set()
    raw_hashes = set(unified_df["sha256"].dropna().astype(str))
    prep_hashes = set(prep_df["processed_sha256"].dropna().astype(str))

    ext_internal_dups = int(ext_df["sha256"].duplicated(keep=False).sum()) if "sha256" in ext_df.columns else 0
    exact_raw_overlap = len(ext_hashes & raw_hashes)
    exact_prep_overlap = len(ext_hashes & prep_hashes)

    ext_ilsvrc_ids = {
        match.group(1)
        for path in ext_df["file_path"].astype(str)
        if (match := re.search(r"ILSVRC2012_val_(\d+)", path))
    }
    tigas_ilsvrc_ids = {
        match.group(1)
        for path in combined_df["source_path"].astype(str)
        if (match := re.search(r"ILSVRC2012_val_(\d+)", path))
    }
    ilsvrc_id_overlap = sorted(ext_ilsvrc_ids & tigas_ilsvrc_ids)

    ext_phashes = np.array(
        [calculate_phash(resolve_path(p, project_root=project_root)) for p in ext_df["file_path"]],
        dtype=np.uint64,
    )
    proj_records = []
    proj_phashes_list = []
    for row in unified_df.itertuples():
        path = resolve_path(row.file_path, project_root=project_root)
        proj_phashes_list.append(calculate_phash(path))
        proj_records.append((row.image_id, row.dataset, row.split, int(row.label), str(row.file_path)))
    proj_phashes = np.array(proj_phashes_list, dtype=np.uint64)

    matches_le_6 = []
    matches_le_10 = 0
    min_distances = []
    if len(proj_phashes) > 0:
        for idx, ext_hash in enumerate(ext_phashes):
            xored = np.bitwise_xor(proj_phashes, ext_hash)
            bytes_view = xored.view(np.uint8).reshape(-1, 8)
            distances = np.unpackbits(bytes_view, axis=1).sum(axis=1)
            min_dist = int(distances.min())
            min_distances.append(min_dist)
            le10_indices = np.where(distances <= 10)[0]
            matches_le_10 += int(len(le10_indices))
            for j in np.where(distances <= 6)[0]:
                proj_id, proj_ds, proj_split, proj_label, _ = proj_records[int(j)]
                matches_le_6.append(
                    {
                        "external_image_id": str(ext_df.iloc[idx]["image_id"]),
                        "project_image_id": str(proj_id),
                        "project_dataset": str(proj_ds),
                        "project_split": str(proj_split),
                        "project_label": proj_label,
                        "hamming_distance": int(distances[int(j)]),
                    }
                )

    tigas_generators = sorted(prep_df["generator_group"].dropna().unique().tolist())

    return {
        "external_rows": int(len(ext_df)),
        "external_internal_duplicate_hashes": ext_internal_dups,
        "exact_sha256_overlap_with_unified_project": int(exact_raw_overlap),
        "exact_sha256_overlap_with_preprocessed_tigas": int(exact_prep_overlap),
        "ilsvrc2012_val_id_overlap_count": int(len(ilsvrc_id_overlap)),
        "ilsvrc2012_val_id_overlap_samples": ilsvrc_id_overlap[:10],
        "phash_project_images_scanned": int(len(proj_phashes)),
        "phash_pairs_hamming_le_6": int(len(matches_le_6)),
        "phash_pairs_hamming_le_10": int(matches_le_10),
        "phash_min_distance_across_all": int(min(min_distances)) if min_distances else None,
        "phash_matches_le_6_samples": matches_le_6[:20],
        "conceptual_overlap_note": (
            "TIGAS training/validation/test already includes 1,286 ILSVRC2012_val real images and "
            "GenImage-derived generator subsets (ADM, BigGAN, Glide, Midjourney, sd14, sd15_1, sd15_2, VQDM, wuk); "
            "Tiny-GenImage (legacy excluded) also uses ImageNet/COCO real photos."
        ),
        "tigas_generator_groups": tigas_generators,
    }


def extract_features_from_images(
    images: list[Image.Image],
    feature_model: torch.nn.Module,
    transform,
    batch_size: int = 32,
) -> np.ndarray:
    batches = []
    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        tensors = torch.stack([transform(img.convert("RGB")) for img in chunk])
        with torch.inference_mode():
            feats = feature_model(tensors).cpu().numpy()
        batches.append(feats)
    return np.vstack(batches).astype(np.float32)


def distribution_stats(values: np.ndarray) -> dict:
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "p10": float(np.quantile(values, 0.10)),
        "p25": float(np.quantile(values, 0.25)),
        "median": float(np.median(values)),
        "p75": float(np.quantile(values, 0.75)),
        "p90": float(np.quantile(values, 0.90)),
        "max": float(np.max(values)),
    }


def evaluate_predictions(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    total = int(len(labels))
    if total == 0:
        raise ValueError("Cannot evaluate zero predictions.")

    real_count = int((labels == 0).sum())
    fake_count = int((labels == 1).sum())
    predicted_fake = (probabilities >= threshold).astype(int)
    confidences = np.where(predicted_fake == 1, probabilities, 1.0 - probabilities)

    base = {
        "sample_count": total,
        "real_count": real_count,
        "fake_count": fake_count,
        "threshold": float(threshold),
        "positive_class_definition": "1 = AI-generated (fake_probability >= threshold)",
        "fake_probability_distribution": distribution_stats(probabilities),
        "predicted_confidence_distribution": distribution_stats(confidences),
        "predicted_fake_rate_at_0_5": float((probabilities >= 0.5).mean()),
    }

    if real_count > 0 and fake_count > 0:
        metrics = evaluate_binary(labels, probabilities, threshold)
        tn, fp = [int(v) for v in metrics["confusion_matrix"][0]]
        fn, tp = [int(v) for v in metrics["confusion_matrix"][1]]
        specificity = float(tn / real_count)
        fpr = float(fp / real_count)
        fnr = float(fn / fake_count)
        return {
            **base,
            "dataset_class_mode": "two_class",
            "true_negatives_real_correct": tn,
            "false_positives_real_flagged_as_ai": fp,
            "true_positives": tp,
            "false_negatives": fn,
            "confusion_matrix": metrics["confusion_matrix"],
            "accuracy": metrics["accuracy"],
            "specificity_real_recall": specificity,
            "false_positive_rate": fpr,
            "precision_fake": metrics["precision"],
            "recall_fake": metrics["recall"],
            "f1_fake": metrics["f1"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "roc_auc": metrics["roc_auc"],
            "false_negative_rate": fnr,
            "uncomputable_metrics_reason": None,
        }

    if real_count > 0 and fake_count == 0:
        fp = int(predicted_fake.sum())
        tn = real_count - fp
        specificity = float(tn / real_count)
        fpr = float(fp / real_count)
        return {
            **base,
            "dataset_class_mode": "real_only",
            "true_negatives_real_correct": tn,
            "false_positives_real_flagged_as_ai": fp,
            "true_positives": 0,
            "false_negatives": 0,
            "confusion_matrix": [[tn, fp], [0, 0]],
            "accuracy": specificity,
            "specificity_real_recall": specificity,
            "false_positive_rate": fpr,
            "precision_fake": None,
            "recall_fake": None,
            "f1_fake": None,
            "balanced_accuracy": None,
            "roc_auc": None,
            "false_negative_rate": None,
            "uncomputable_metrics_reason": "External dataset contains 0 valid AI-generated (label=1) images.",
        }

    tp = int(predicted_fake.sum())
    fn = fake_count - tp
    recall = float(tp / fake_count)
    fnr = float(fn / fake_count)
    return {
        **base,
        "dataset_class_mode": "fake_only",
        "true_negatives_real_correct": 0,
        "false_positives_real_flagged_as_ai": 0,
        "true_positives": tp,
        "false_negatives": fn,
        "confusion_matrix": [[0, 0], [fn, tp]],
        "accuracy": recall,
        "specificity_real_recall": None,
        "false_positive_rate": None,
        "precision_fake": None,
        "recall_fake": recall,
        "f1_fake": None,
        "balanced_accuracy": None,
        "roc_auc": None,
        "false_negative_rate": fnr,
        "uncomputable_metrics_reason": (
            "External dataset contains 0 valid real (label=0) images; real-class and two-class "
            "metrics (specificity, FPR, precision, F1, balanced accuracy, ROC-AUC) are undefined."
        ),
    }


def subgroup_analysis(ext_df: pd.DataFrame, probabilities: np.ndarray, threshold: float) -> dict:
    work = ext_df.copy()
    work["fake_probability"] = probabilities
    work["predicted_fake"] = (probabilities >= threshold).astype(int)

    def aspect_bucket(row) -> str:
        w, h = int(row["actual_width"]), int(row["actual_height"])
        if w == h:
            return "square"
        return "landscape" if w > h else "portrait"

    def resolution_bucket(row) -> str:
        max_dim = max(int(row["actual_width"]), int(row["actual_height"]))
        if max_dim < 400:
            return "small_lt_400px"
        if max_dim <= 600:
            return "medium_400_to_600px"
        return "large_gt_600px"

    work["aspect_bucket"] = work.apply(aspect_bucket, axis=1)
    work["resolution_bucket"] = work.apply(resolution_bucket, axis=1)

    def summarize(group_col: str) -> dict:
        out = {}
        for key, part in work.groupby(group_col, observed=False):
            probs = part["fake_probability"].to_numpy()
            labels = part["label"].to_numpy(dtype=int)
            pred = (probs >= threshold).astype(int)
            n = int(len(probs))
            real_n = int((labels == 0).sum())
            fake_n = int((labels == 1).sum())
            tn = int(((labels == 0) & (pred == 0)).sum())
            fp = int(((labels == 0) & (pred == 1)).sum())
            tp = int(((labels == 1) & (pred == 1)).sum())
            fn = int(((labels == 1) & (pred == 0)).sum())
            out[str(key)] = {
                "sample_count": n,
                "real_count": real_n,
                "fake_count": fake_n,
                "true_negatives": tn,
                "false_positives": fp,
                "true_positives": tp,
                "false_negatives": fn,
                "accuracy": float((pred == labels).mean()) if n else None,
                "specificity": float(tn / real_n) if real_n else None,
                "false_positive_rate": float(fp / real_n) if real_n else None,
                "recall_fake": float(tp / fake_n) if fake_n else None,
                "mean_fake_probability": float(probs.mean()) if n else None,
            }
        return out

    result = {
        "by_aspect_ratio": summarize("aspect_bucket"),
        "by_resolution": summarize("resolution_bucket"),
        "by_format": summarize("actual_format"),
        "by_mode": summarize("actual_mode"),
    }

    if len(work) >= 4 and work["actual_file_size_bytes"].nunique() >= 4:
        try:
            work["size_quartile"] = pd.qcut(
                work["actual_file_size_bytes"],
                q=4,
                labels=["Q1_smallest", "Q2", "Q3", "Q4_largest"],
            )
            result["by_file_size_quartile"] = summarize("size_quartile")
        except ValueError:
            pass

    return result


def evaluate_external_manifest(
    external_manifest: Path,
    model_path: Path = DEFAULT_MODEL_PATH,
    output_path: Path | None = None,
    check_project_overlap: bool = True,
    include_robustness: bool = True,
    project_root: Path = ROOT,
    feature_model: torch.nn.Module | None = None,
    transform=None,
) -> dict:
    ext_df, base_images = load_and_validate_external_manifest(
        external_manifest,
        project_root=project_root,
    )
    labels = ext_df["label"].to_numpy(dtype=int)

    bundle = joblib.load(model_path)
    classifier = bundle["pipeline"]
    threshold = float(bundle["threshold"])

    if feature_model is None or transform is None:
        weights = models.ResNet18_Weights.DEFAULT
        feature_model = models.resnet18(weights=weights)
        feature_model.fc = torch.nn.Identity()
        feature_model.eval()
        transform = weights.transforms()

    independence = None
    audit_records = []
    if check_project_overlap:
        unified_df = pd.read_csv(DEFAULT_UNIFIED_MANIFEST)
        combined_df = pd.read_csv(DEFAULT_COMBINED_MANIFEST)
        prep_df = pd.read_csv(DEFAULT_PREP_MANIFEST)
        if DEFAULT_EXTERNAL_AUDIT.is_file():
            audit_records = pd.read_csv(DEFAULT_EXTERNAL_AUDIT).to_dict(orient="records")
        independence = run_independence_checks(
            ext_df,
            unified_df,
            combined_df,
            prep_df,
            project_root=project_root,
        )

    original_features = extract_features_from_images(base_images, feature_model, transform)
    original_probs = classifier.predict_proba(original_features)[:, 1]
    baseline_metrics = evaluate_predictions(labels, original_probs, threshold)
    subgroups = subgroup_analysis(ext_df, original_probs, threshold)

    robustness_results = {"original": baseline_metrics}
    if include_robustness:
        for t_name in ROBUSTNESS_TRANSFORMS:
            if t_name == "original":
                continue
            transformed_imgs = [transform_image(img, t_name) for img in base_images]
            t_features = extract_features_from_images(transformed_imgs, feature_model, transform)
            t_probs = classifier.predict_proba(t_features)[:, 1]
            robustness_results[t_name] = evaluate_predictions(labels, t_probs, threshold)

    class_mode = baseline_metrics["dataset_class_mode"]
    if class_mode == "two_class":
        dataset_status = "two_class_external_evaluation"
    elif class_mode == "real_only":
        dataset_status = "partial_single_class_real_only_blocked_for_fake_recall"
    else:
        dataset_status = "partial_single_class_fake_only_blocked_for_specificity"

    report = {
        "model_version": "aegisvision_resnet18_feature_v1",
        "model_path": str(model_path),
        "threshold": threshold,
        "external_manifest": str(external_manifest),
        "external_audit_summary": audit_records,
        "dataset_status": dataset_status,
        "independence_checks": independence,
        "original_evaluation": baseline_metrics,
        "subgroups": subgroups,
        "robustness_transformations": robustness_results,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate frozen AegisVision production model on external data.")
    parser.add_argument("--external-manifest", type=Path, default=DEFAULT_EXTERNAL_MANIFEST)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--skip-overlap", action="store_true")
    parser.add_argument("--skip-robustness", action="store_true")
    args = parser.parse_args()

    report = evaluate_external_manifest(
        external_manifest=args.external_manifest,
        model_path=args.model,
        output_path=args.output,
        check_project_overlap=not args.skip_overlap,
        include_robustness=not args.skip_robustness,
    )
    print(f"Saved P4 external evaluation metrics ({report['dataset_status']}) to {args.output}")


if __name__ == "__main__":
    main()
