
from pathlib import Path
import pandas as pd
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
MANIFEST = ROOT / "data" / "manifests" / "aegisvision_combined_manifest.csv"

OUTPUT = REPORTS / "combined_dataset_bias_report.md"


def read_csv_if_exists(path):
    if path.exists():
        return pd.read_csv(path)
    print(f"Warning: Missing report: {path}")
    return None


def section_from_csv(title, path):
    df = read_csv_if_exists(path)

    if df is None:
        return f"\n## {title}\n\nSource CSV was not found.\n"

    return (
        f"\n## {title}\n\n"
        f"Source file: `{path.relative_to(ROOT)}`\n\n"
        f"```text\n{df.to_string(index=False)}\n```\n"
    )


def main():
    REPORTS.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(MANIFEST)

    total = len(manifest)
    label_counts = manifest["label"].value_counts().sort_index()
    source_counts = manifest["dataset_source"].value_counts()

    real_count = int(label_counts.get(0, 0))
    fake_count = int(label_counts.get(1, 0))

    report = f"""# AegisVision — Combined Dataset Bias Audit

Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

## 1. Purpose

This report documents dataset integrity, composition, metadata shortcuts,
and evaluation risks for the AegisVision real-versus-AI-generated image
classification research project.

The purpose of this audit is not to claim high model accuracy. It is to
identify possible confounding signals and improve the reliability of
future experiments.

## 2. Dataset Summary

- Total manifest rows: {total}
- Real images (label 0): {real_count}
- AI-generated images (label 1): {fake_count}

### Dataset sources

```text
{source_counts.to_string()}
```

### Class counts

```text
{label_counts.to_string()}
```

## 3. Dataset Integrity

Earlier audits checked image existence, readability, and exact hashes.
Exact-hash checks do not guarantee that resized, cropped, recompressed,
or visually similar duplicates are absent.

## 4. Metadata Shortcut Risk

Metadata-only classifiers previously achieved:

- Combined dataset accuracy: approximately 90.93%
- Combined dataset ROC AUC: approximately 0.9678
- Original-source metadata ROC AUC: 1.000
- TIGAS metadata ROC AUC: approximately 0.9660

These results indicate that width, height, aspect ratio, pixel count,
and file size can strongly correlate with the class labels.

A model may exploit these signals rather than learning robust visual
differences between real and generated imagery.

## 5. Interpretation and Limitations

1. Metadata-only performance is a warning about possible dataset shortcuts.
2. Random train/test splits can preserve source-specific patterns across
   both partitions.
3. Near-perfect scores do not automatically imply generalization to
   unseen image generators, datasets, or real-world images.
4. Exact duplicate audits do not detect perceptual duplicates.
5. The existing original dataset split has already been used in previous
   experiments and should not be treated as a pristine final benchmark.
6. A combined dataset with different sources and collection processes may
   contain source-related confounding.
7. Results should be reported transparently, including weak performance
   and limitations.

## 6. Recommended Next Research Actions

- Create a dedicated held-out evaluation set from independent sources.
- Avoid splitting near-duplicate or related images across partitions.
- Evaluate separately by dataset source and image-generation family.
- Compare metadata-only, visual-only, and combined-feature models.
- Use image preprocessing that standardizes dimensions while documenting
  its effect.
- Report accuracy, balanced accuracy, precision, recall, F1, ROC AUC,
  and confusion matrices.
- Inspect false positives and false negatives.
- Do not tune repeatedly against the final test set.
- Do not claim 98–99% accuracy unless independently validated.

## 7. Supporting CSV Reports

"""

    report += section_from_csv(
        "Path and Readability Audit",
        REPORTS / "combined_dataset_path_audit.csv"
    )

    report += section_from_csv(
        "File Size and Resolution Analysis",
        REPORTS / "file_resolution_bias_analysis.csv"
    )

    report += section_from_csv(
        "Combined Metadata-Only Baseline",
        REPORTS / "metadata_only_baseline_metrics.csv"
    )

    report += section_from_csv(
        "Metadata Audit by Dataset Source",
        REPORTS / "source_wise_metadata_audit.csv"
    )

    report += """
## 8. Generated Bias Visualization Files

The following plots were generated during Step 18:

- `reports/metadata_bias_plots/aspect_ratio_bias.png`
- `reports/metadata_bias_plots/file_size_mb_bias.png`
- `reports/metadata_bias_plots/resolution_megapixels_bias.png`
- `reports/metadata_bias_plots/width_bias.png`
- `reports/metadata_bias_plots/height_bias.png`

## 9. Conclusion

The combined dataset provides more diversity than the original sample,
but metadata audits reveal substantial class-correlated signals.
A reliable research model must demonstrate that it performs well beyond
these shortcuts using carefully designed, independent evaluation.

High accuracy alone is not sufficient evidence of robust AI-image
detection.
"""

    OUTPUT.write_text(report, encoding="utf-8")

    print("Dataset bias report created successfully!")
    print(f"Report path: {OUTPUT}")
    print(f"Total images summarized: {total}")
    print(f"Real images: {real_count}")
    print(f"AI-generated images: {fake_count}")


if __name__ == "__main__":
    main()
