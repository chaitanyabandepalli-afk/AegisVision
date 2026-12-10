
from pathlib import Path
import hashlib
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data" / "manifests" / "aegisvision_combined_manifest.csv"
OUTPUT = ROOT / "reports" / "combined_dataset_path_audit.csv"

df = pd.read_csv(MANIFEST)

results = []

print("Checking image paths and readability...")

for _, row in df.iterrows():
    path = ROOT / str(row["file_path"])

    record = {
        "image_id": row["image_id"],
        "dataset_source": row["dataset_source"],
        "file_path": str(path),
        "exists": path.is_file(),
        "readable": False,
        "sha256": ""
    }

    if path.is_file():
        try:
            with Image.open(path) as img:
                img.verify()

            record["readable"] = True

            digest = hashlib.sha256()

            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(chunk)

            record["sha256"] = digest.hexdigest()

        except Exception:
            record["readable"] = False

    results.append(record)

audit = pd.DataFrame(results)

audit.to_csv(OUTPUT, index=False)

print("\n===== PATH AND IMAGE VALIDATION =====")
print("Manifest rows:", len(df))
print("Existing files:", audit["exists"].sum())
print("Readable images:", audit["readable"].sum())
print("Missing files:", (~audit["exists"]).sum())
print("Unreadable images:", (audit["exists"] & ~audit["readable"]).sum())

valid = audit[audit["readable"]].copy()

original_hashes = set(
    valid.loc[
        valid["dataset_source"] == "AegisVision_Original",
        "sha256"
    ]
)

tigas_hashes = set(
    valid.loc[
        valid["dataset_source"] == "TIGAS",
        "sha256"
    ]
)

cross_duplicates = original_hashes.intersection(tigas_hashes)

print("\n===== CROSS-DATASET DUPLICATE AUDIT =====")
print("Unique original hashes:", len(original_hashes))
print("Unique TIGAS hashes:", len(tigas_hashes))
print("Exact cross-dataset duplicate hashes:", len(cross_duplicates))

if cross_duplicates:
    duplicate_rows = valid[valid["sha256"].isin(cross_duplicates)]
    print("\nDuplicate image records:")
    print(duplicate_rows[["dataset_source", "file_path", "sha256"]].to_string(index=False))

print("\nAudit saved to:", OUTPUT)
