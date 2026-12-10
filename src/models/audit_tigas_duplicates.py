
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

input_csv = ROOT / "reports" / "tigas_full_validation.csv"
output_csv = ROOT / "reports" / "tigas_duplicate_audit.csv"

df = pd.read_csv(input_csv)

valid = df[df["valid_image"] == True].copy()

# Find every row belonging to a repeated hash
duplicates = valid[
    valid["sha256"].duplicated(keep=False)
].sort_values("sha256")

duplicates.to_csv(output_csv, index=False)

print("\n===== TIGAS DUPLICATE AUDIT =====")

if duplicates.empty:
    print("No exact duplicates found.")
else:
    print("Duplicate rows:", len(duplicates))
    print("Duplicate hash groups:", duplicates["sha256"].nunique())

    print("\nDuplicate details:")
    print(
        duplicates[
            ["sha256", "label", "source_path", "local_path"]
        ].to_string(index=False)
    )

    print("\nCross-label duplicate groups:")

    for hash_value, group in duplicates.groupby("sha256"):
        if group["label"].nunique() > 1:
            print("\nWARNING: Same image has different labels!")
            print(group[["label", "source_path"]].to_string(index=False))

print("\nAudit saved to:")
print(output_csv)
