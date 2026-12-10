from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from aegisvision.dataset import find_duplicate_hashes, inspect_image, resolve_image_path


def first_present(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    return next((column for column in candidates if column in frame.columns), None)


def build_unified_manifest(project_root: Path, manifest_path: Path) -> tuple[pd.DataFrame, dict]:
    source = pd.read_csv(manifest_path)

    path_column = first_present(
        source,
        ["file_path", "image_path", "filepath", "path", "source_path", "processed_path"],
    )
    split_column = first_present(source, ["experiment_split", "split"])
    group_column = first_present(source, ["generator_group", "generator", "source"])
    dataset_column = first_present(source, ["dataset_source", "dataset"])

    if path_column is None:
        raise ValueError("The source manifest has no recognized image path column.")
    if "label" not in source.columns:
        raise ValueError("The source manifest has no label column.")
    if split_column is None:
        raise ValueError("The source manifest has no recognized split column.")

    records = []
    for index, row in source.iterrows():
        path_value = row[path_column]
        path = resolve_image_path(project_root, path_value)
        audit = inspect_image(path) if path is not None else inspect_image(Path(""))

        label_value = row["label"]
        if isinstance(label_value, str):
            normalized_label = label_value.lower().strip()
            if normalized_label in {"real", "authentic", "nature", "0"}:
                label = 0
            elif normalized_label in {"fake", "ai", "synthetic", "generated", "1"}:
                label = 1
            else:
                label = None
        else:
            label = int(label_value) if pd.notna(label_value) and int(label_value) in (0, 1) else None

        dataset = str(row[dataset_column]) if dataset_column and pd.notna(row[dataset_column]) else "unknown"
        generator_group = (
            str(row[group_column])
            if group_column and pd.notna(row[group_column])
            else "unknown"
        )

        split = str(row[split_column])

        records.append(
            {
                "image_id": str(row.get("image_id", f"row_{index:08d}")),
                "file_path": str(path) if path is not None else str(path_value),
                "label": label,
                "dataset": dataset,
                "source": str(row.get("dataset_source", dataset)),
                "generator_group": generator_group,
                "split": split,
                "exists": audit["exists"],
                "readable": audit["readable"],
                "width": audit["width"],
                "height": audit["height"],
                "format": audit["format"],
                "mode": audit["mode"],
                "file_size_bytes": audit["file_size_bytes"],
                "sha256": audit["sha256"],
                "integrity_error": audit["error"],
            }
        )

    unified = pd.DataFrame(records)
    duplicate_hashes = find_duplicate_hashes(unified)
    unified["duplicate_hash"] = unified["sha256"].isin(duplicate_hashes)

    hash_split_counts = (
        unified[unified["sha256"].notna()]
        .groupby("sha256")["split"]
        .nunique()
    )
    split_leak_hashes = set(hash_split_counts[hash_split_counts > 1].index)
    unified["split_hash_leak"] = unified["sha256"].isin(split_leak_hashes)

    group_split_counts = (
        unified[unified["generator_group"] != "unknown"]
        .groupby("generator_group")["split"]
        .nunique()
    )
    split_leak_groups = set(group_split_counts[group_split_counts > 1].index)
    unified["group_split_leak"] = unified["generator_group"].isin(split_leak_groups)

    label_conflicts = unified[
        unified["integrity_error"].isna()
        & unified["label"].isna()
    ]

    summary = {
        "source_manifest": str(manifest_path),
        "total_rows": int(len(unified)),
        "readable_images": int(unified["readable"].sum()),
        "missing_or_unreadable": int((~unified["readable"]).sum()),
        "zero_byte_files": int(
            (unified["file_size_bytes"].fillna(0) == 0).sum()
        ),
        "invalid_labels": int(unified["label"].isna().sum()),
        "duplicate_hashes": int(
            unified.loc[unified["duplicate_hash"], "sha256"].nunique()
        ),
        "duplicate_rows": int(unified["duplicate_hash"].sum()),
        "hash_split_leak_rows": int(unified["split_hash_leak"].sum()),
        "generator_split_leak_rows": int(unified["group_split_leak"].sum()),
        "label_conflict_rows": int(len(label_conflicts)),
        "label_counts": unified["label"].value_counts(dropna=False).to_dict(),
        "dataset_counts": unified["dataset"].value_counts(dropna=False).to_dict(),
        "split_counts": unified["split"].value_counts(dropna=False).to_dict(),
    }
    return unified, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a unified, integrity-checked manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data" / "manifests" / "aegisvision_combined_hashed_manifest.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data" / "manifests" / "aegisvision_unified_manifest.csv",
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=ROOT / "reports" / "dataset_integrity_audit.csv",
    )
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=ROOT / "reports" / "dataset_integrity_summary.json",
    )
    args = parser.parse_args()

    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT / args.manifest
    output_path = args.output if args.output.is_absolute() else ROOT / args.output
    audit_path = args.audit_output if args.audit_output.is_absolute() else ROOT / args.audit_output
    summary_path = args.summary_output if args.summary_output.is_absolute() else ROOT / args.summary_output

    unified, summary = build_unified_manifest(ROOT, manifest_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    unified.to_csv(output_path, index=False)

    audit = unified[
        [
            "image_id",
            "dataset",
            "source",
            "generator_group",
            "split",
            "file_path",
            "label",
            "exists",
            "readable",
            "width",
            "height",
            "format",
            "file_size_bytes",
            "sha256",
            "duplicate_hash",
            "split_hash_leak",
            "group_split_leak",
            "integrity_error",
        ]
    ]
    audit.to_csv(audit_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print("Unified manifest:", output_path)
    print("Integrity audit:", audit_path)


if __name__ == "__main__":
    main()
