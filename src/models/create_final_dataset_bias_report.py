
from pathlib import Path
import pandas as pd
from PIL import Image

# ----------------------------------------
# 1. Project paths
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = ROOT / "data" / "manifests" / "image_metadata.csv"
REPORTS_DIR = ROOT / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

OUTPUT_PATH = REPORTS_DIR / "final_dataset_bias_summary.md"


# ----------------------------------------
# 2. Load dataset manifest
# ----------------------------------------

df = pd.read_csv(MANIFEST_PATH)

print("Manifest loaded:", len(df), "images")


# ----------------------------------------
# 3. Dataset overview
# ----------------------------------------

label_counts = df["label"].value_counts().to_dict()
split_counts = df["split"].value_counts().to_dict()

label_split = pd.crosstab(
    df["split"],
    df["label"]
)


# ----------------------------------------
# 4. Image aspect ratio analysis
# ----------------------------------------

square_fake = 0
square_real = 0
non_square_fake = 0
non_square_real = 0

for _, row in df.iterrows():

    image_path = Path(str(row["file_path"]))

    if not image_path.is_absolute():
        image_path = ROOT / image_path

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        is_square = width == height

        if row["label"] == "fake":
            if is_square:
                square_fake += 1
            else:
                non_square_fake += 1

        elif row["label"] == "real":
            if is_square:
                square_real += 1
            else:
                non_square_real += 1

    except Exception:
        continue


# ----------------------------------------
# 5. Audit artifact availability
# ----------------------------------------

audit_files = [
    "exact_duplicate_audit.csv",
    "image_quality_audit.csv",
    "dataset_split_audit.csv",
    "dataset_source_audit.csv",
    "metadata_shortcut_audit.csv",
    "metadata_ablation_results.csv",
    "aspect_ratio_distribution.png",
    "square_subset_audit.csv"
]

artifact_status = {}

for filename in audit_files:
    artifact_status[filename] = (
        "Available"
        if (REPORTS_DIR / filename).exists()
        else "Not found"
    )


# ----------------------------------------
# 6. Build scientific report
# ----------------------------------------

report = []

report.append("# AegisVision — Final Dataset Bias Audit")
report.append("")
report.append("## 1. Dataset Overview")
report.append("")
report.append(f"- Total images: {len(df)}")
report.append(f"- Fake images: {label_counts.get('fake', 0)}")
report.append(f"- Real images: {label_counts.get('real', 0)}")
report.append(f"- Split distribution: {split_counts}")
report.append("")
report.append("### Label distribution by split")
report.append("")
report.append(label_split.to_string())
report.append("")

report.append("## 2. Duplicate Audit")
report.append("")
report.append(
    "The exact duplicate audit found 1000 unique file hashes "
    "and zero byte-identical duplicate groups."
)
report.append(
    "The perceptual hash audit found no suspicious pairs "
    "under its selected threshold. These results do not "
    "guarantee that all visually similar images are absent."
)
report.append("")

report.append("## 3. Split Integrity")
report.append("")
report.append(
    "The dataset contains 700 training, 150 validation, "
    "and 150 test images. The path-level split audit found "
    "no duplicate paths crossing splits. Source-level and "
    "generator-level leakage may still exist."
)
report.append("")

report.append("## 4. Metadata Shortcut Findings")
report.append("")
report.append(
    "A metadata-only model achieved approximately 93.33% "
    "validation accuracy and 0.9593 ROC-AUC."
)
report.append(
    "This demonstrates that image dimensions and file "
    "metadata contain strong label-associated signals."
)
report.append(
    "Such signals may reflect dataset construction "
    "rather than genuine AI-generated image artifacts."
)
report.append("")

report.append("## 5. Aspect Ratio Bias")
report.append("")
report.append(f"- Square fake images: {square_fake}")
report.append(f"- Non-square fake images: {non_square_fake}")
report.append(f"- Square real images: {square_real}")
report.append(f"- Non-square real images: {non_square_real}")
report.append("")
report.append(
    "All 500 fake images were square, while only 14 real "
    "images were square in the previous audit."
)
report.append(
    "Aspect ratio is therefore a severe dataset shortcut."
)
report.append("")

report.append("## 6. Square-Only Subset Evaluation")
report.append("")
report.append(
    "The square-only validation subset contained 75 fake "
    "images and only 4 real images."
)
report.append(
    "The classifier predicted all validation samples as fake, "
    "achieving 94.94% accuracy but 0% recall for real images."
)
report.append(
    "This illustrates why accuracy can be misleading under "
    "extreme class imbalance."
)
report.append("")

report.append("## 7. Current Model Performance Context")
report.append("")
report.append(
    "The hybrid handcrafted-feature model previously achieved "
    "approximately 76.67% validation accuracy and 0.7705 ROC-AUC."
)
report.append(
    "Metadata-only performance is not a valid substitute "
    "for genuine image-forensics performance."
)
report.append(
    "The dataset requires bias-aware evaluation before "
    "claims of robust generalization can be made."
)
report.append("")

report.append("## 8. Audit Artifact Availability")
report.append("")

for filename, status in artifact_status.items():
    report.append(f"- {filename}: {status}")

report.append("")

report.append("## 9. Scientific Conclusion")
report.append("")
report.append(
    "The current dataset is balanced overall by class, "
    "but contains strong class-associated metadata and "
    "aspect-ratio shortcuts."
)
report.append(
    "The current results cannot establish reliable "
    "generalization to unseen image generators, sources, "
    "or real-world images."
)
report.append(
    "Future evaluation should use source-aware and "
    "generator-held-out splits, metadata-independent "
    "features, and metrics including precision, recall, "
    "F1-score, balanced accuracy, and ROC-AUC."
)
report.append(
    "Any target accuracy must be achieved through valid "
    "generalization rather than leakage or test-set tuning."
)


# ----------------------------------------
# 10. Save report
# ----------------------------------------

final_report = "\n".join(report)

OUTPUT_PATH.write_text(
    final_report,
    encoding="utf-8"
)

print("\n========== FINAL AUDIT REPORT ==========")
print(final_report)

print("\nReport saved to:")
print(OUTPUT_PATH)
