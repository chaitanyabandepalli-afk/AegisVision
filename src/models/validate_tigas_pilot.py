
from pathlib import Path
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

pilot_csv = ROOT / "data" / "manifests" / "tigas_pilot_download.csv"
report_csv = ROOT / "reports" / "tigas_pilot_validation.csv"

df = pd.read_csv(pilot_csv)

results = []

for _, row in df.iterrows():
    local_path = ROOT / str(row["local_path"])

    valid = False
    width = None
    height = None
    error = ""

    try:
        with Image.open(local_path) as img:
            img.verify()

        with Image.open(local_path) as img:
            width, height = img.size

        valid = True

    except Exception as e:
        error = str(e)

    results.append({
        "image_path": row["image_path"],
        "label": row["label"],
        "file_exists": local_path.exists(),
        "valid_image": valid,
        "width": width,
        "height": height,
        "error": error
    })

report = pd.DataFrame(results)

report_csv.parent.mkdir(parents=True, exist_ok=True)
report.to_csv(report_csv, index=False)

print("\n===== TIGAS PILOT VALIDATION =====")
print("Total records:", len(report))
print("Files existing:", report["file_exists"].sum())
print("Valid images:", report["valid_image"].sum())
print("Invalid images:", (~report["valid_image"]).sum())

print("\nValidation report:")
print(report_csv)
