
import pandas as pd
import hashlib
from pathlib import Path
from collections import defaultdict

manifest = pd.read_csv(
    "data/manifests/image_metadata.csv"
)

groups = defaultdict(list)

print("Scanning images for exact duplicates...")

for _, row in manifest.iterrows():

    path = Path(row["file_path"])

    if not path.exists():
        print("Missing file:", path)
        continue

    sha256 = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    groups[sha256].append({
        "file_path": str(path),
        "label": row["label"],
        "split": row["split"]
    })

duplicates = []

for image_hash, records in groups.items():

    if len(records) > 1:

        for record in records:
            record["sha256"] = image_hash
            record["duplicate_count"] = len(records)
            duplicates.append(record)

duplicate_df = pd.DataFrame(duplicates)

Path("reports").mkdir(
    parents=True,
    exist_ok=True
)

duplicate_df.to_csv(
    "reports/exact_duplicate_audit.csv",
    index=False
)

print("\n========== EXACT DUPLICATE AUDIT ==========")
print("Images scanned:", len(manifest))
print("Unique hashes:", len(groups))
print("Duplicate groups:", sum(
    1 for records in groups.values()
    if len(records) > 1
))
print("Duplicate files:", len(duplicates))

if not duplicate_df.empty:

    print("\nDuplicate records:")
    print(duplicate_df[
        ["file_path", "label", "split", "duplicate_count"]
    ].to_string(index=False))

print("\nAudit saved to reports/exact_duplicate_audit.csv")
