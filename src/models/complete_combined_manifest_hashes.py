
from pathlib import Path
import hashlib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

manifest_path = ROOT / "data" / "manifests" / "aegisvision_combined_manifest.csv"

output_path = ROOT / "data" / "manifests" / "aegisvision_combined_hashed_manifest.csv"

df = pd.read_csv(manifest_path)


def calculate_sha256(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


updated_hashes = []
failed_files = []

for index, row in df.iterrows():
    file_path = Path(str(row["file_path"]))

    if not file_path.is_absolute():
        file_path = ROOT / file_path

    try:
        if not file_path.exists():
            raise FileNotFoundError(str(file_path))

        # Recalculate every hash for consistent coverage
        updated_hashes.append(calculate_sha256(file_path))

    except Exception as error:
        updated_hashes.append(None)
        failed_files.append((row["image_id"], str(error)))

df["sha256"] = updated_hashes

df.to_csv(output_path, index=False)

print("\n========== COMPLETE HASH AUDIT ==========")
print("Total images:", len(df))
print("Missing hashes:", df["sha256"].isna().sum())
print("Unique hashes:", df["sha256"].nunique())
print("Duplicate hashes:", df["sha256"].duplicated().sum())
print("Failed files:", len(failed_files))

print("\n========== HASHES ACROSS SPLITS ==========")

hash_split_counts = (
    df.dropna(subset=["sha256"])
    .groupby("sha256")["split"]
    .nunique()
)

print(
    "Hashes appearing across multiple splits:",
    (hash_split_counts > 1).sum()
)

print("\nUpdated manifest saved to:")
print(output_path)
