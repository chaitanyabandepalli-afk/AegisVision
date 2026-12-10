
from pathlib import Path
import pandas as pd
from PIL import Image
import hashlib

ROOT = Path(__file__).resolve().parents[2]

report_path = ROOT / "reports" / "tigas_download_report.csv"
output_path = ROOT / "reports" / "tigas_full_validation.csv"

df = pd.read_csv(report_path)

results = []
hashes = {}

print("Validating TIGAS images...")

for index, row in df.iterrows():

    local_path = ROOT / str(row["local_path"])
    valid = False
    width = None
    height = None
    error = ""
    sha256 = ""

    try:
        with Image.open(local_path) as img:
            img.verify()

        with Image.open(local_path) as img:
            width, height = img.size

        # Calculate exact file hash
        sha256 = hashlib.sha256(
            local_path.read_bytes()
        ).hexdigest()

        valid = True

        if sha256 in hashes:
            duplicate_of = hashes[sha256]
        else:
            hashes[sha256] = str(row["source_path"])
            duplicate_of = ""

    except Exception as exc:
        error = str(exc)
        duplicate_of = ""

    results.append({
        "image_id": row["image_id"],
        "source_path": row["source_path"],
        "label": row["label"],
        "local_path": row["local_path"],
        "valid_image": valid,
        "width": width,
        "height": height,
        "sha256": sha256,
        "duplicate_of": duplicate_of,
        "error": error
    })

    if (index + 1) % 500 == 0:
        print(f"Checked {index + 1}/{len(df)}")

result_df = pd.DataFrame(results)

output_path.parent.mkdir(parents=True, exist_ok=True)
result_df.to_csv(output_path, index=False)

valid_df = result_df[result_df["valid_image"]]

print("\n========== TIGAS VALIDATION ==========")
print("Manifest rows:", len(df))
print("Valid images:", len(valid_df))
print("Invalid images:", len(result_df) - len(valid_df))

print("\nValid label counts:")
print(valid_df["label"].value_counts())

print("\nExact duplicate groups:")
print(
    valid_df[
        valid_df["sha256"].duplicated(keep=False)
    ].shape[0]
)

print("\nDimensions:")
print(valid_df.groupby("label")[["width", "height"]].describe())

print("\nValidation report:")
print(output_path)
