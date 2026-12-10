
from pathlib import Path
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

manifest_path = (
    ROOT / "data" / "manifests"
    / "aegisvision_group_experiment_manifest.csv"
)

report_path = (
    ROOT / "reports"
    / "group_experiment_image_readability.csv"
)

df = pd.read_csv(manifest_path)

experiment = df[
    df["experiment_split"].isin(
        ["train", "validation", "test"]
    )
].copy()

results = []

print("Auditing image readability...")

for _, row in experiment.iterrows():
    path = Path(str(row["file_path"]))

    if not path.is_absolute():
        path = ROOT / path

    status = "OK"
    error_message = ""

    try:
        with Image.open(path) as image:
            image.verify()

        # Reopen and fully decode the image.
        with Image.open(path) as image:
            image.load()

    except Exception as error:
        status = "FAILED"
        error_message = str(error)

    results.append({
        "image_id": row["image_id"],
        "experiment_split": row["experiment_split"],
        "label": row["label"],
        "file_path": str(path),
        "status": status,
        "error": error_message
    })

audit = pd.DataFrame(results)

report_path.parent.mkdir(parents=True, exist_ok=True)
audit.to_csv(report_path, index=False)

print("\n========== READABILITY AUDIT ==========")
print("Images checked:", len(audit))
print("Readable:", (audit["status"] == "OK").sum())
print("Failed:", (audit["status"] == "FAILED").sum())

print("\n========== FAILURES BY SPLIT ==========")
print(
    audit[audit["status"] == "FAILED"]
    ["experiment_split"]
    .value_counts()
)

print("\nReport saved to:")
print(report_path)
