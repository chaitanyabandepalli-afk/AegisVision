
from pathlib import Path
import pandas as pd
import requests
from PIL import Image
from io import BytesIO
import time

# ==========================================
# 1. Project paths
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data" / "manifests" / "tigas_selected_5000.csv"
OUTPUT = ROOT / "data" / "raw" / "tigas" / "downloaded"
REPORT = ROOT / "reports" / "tigas_download_report.csv"

REPO = "H1merka/TIGAS_dataset"
BASE_URL = (
    f"https://huggingface.co/datasets/{REPO}"
    "/resolve/main/train/"
)

# ==========================================
# 2. Read manifest
# ==========================================

df = pd.read_csv(MANIFEST)

if len(df) != 5000:
    raise ValueError(f"Expected 5000 rows, found {len(df)}")

df = df.drop_duplicates(subset="image_path")

print("Images selected:", len(df))

session = requests.Session()

results = []

# ==========================================
# 3. Download and validate
# ==========================================

for i, row in df.iterrows():

    source_path = str(row["image_path"]).replace("\\", "/")
    label = int(row["label"])

    category = "real" if label == 0 else "fake"

    folder = OUTPUT / category
    folder.mkdir(parents=True, exist_ok=True)

    filename = f"tigas_{i:05d}_{Path(source_path).name}"
    destination = folder / filename

    status = "failed"
    error_message = ""
    file_size = 0

    # Resume: skip already valid downloaded images
    if destination.exists():
        try:
            with Image.open(destination) as img:
                img.verify()

            status = "already_downloaded"
            file_size = destination.stat().st_size

        except Exception:
            destination.unlink(missing_ok=True)

    # Download if not already valid
    if status == "failed":

        url = BASE_URL + source_path

        for attempt in range(3):

            try:
                response = session.get(
                    url,
                    timeout=90,
                    stream=True
                )

                if response.status_code != 200:
                    error_message = f"HTTP {response.status_code}"
                    response.close()
                    time.sleep(2)
                    continue

                data = BytesIO()

                for chunk in response.iter_content(1024 * 64):
                    if chunk:
                        data.write(chunk)

                response.close()

                image_bytes = data.getvalue()

                # Validate before saving
                with Image.open(BytesIO(image_bytes)) as img:
                    img.verify()

                # Save only valid image content
                destination.write_bytes(image_bytes)

                status = "success"
                file_size = len(image_bytes)
                error_message = ""
                break

            except Exception as exc:
                error_message = str(exc)
                time.sleep(2)

    results.append({
        "image_id": f"tigas_{i:05d}",
        "source_path": source_path,
        "label": label,
        "local_path": str(destination.relative_to(ROOT))
            if status in ["success", "already_downloaded"]
            else "",
        "status": status,
        "file_size_bytes": file_size,
        "error": error_message
    })

    # Save report periodically, so interruption doesn't lose progress
    if len(results) % 50 == 0:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results).to_csv(REPORT, index=False)

        successes = sum(
            r["status"] in ["success", "already_downloaded"]
            for r in results
        )

        print(
            f"Processed {len(results)}/{len(df)} | "
            f"Successful: {successes}"
        )

# ==========================================
# 4. Final report
# ==========================================

REPORT.parent.mkdir(parents=True, exist_ok=True)

report_df = pd.DataFrame(results)
report_df.to_csv(REPORT, index=False)

print("\n========== DOWNLOAD COMPLETE ==========")
print("Total processed:", len(report_df))
print("Downloaded:", (report_df["status"] == "success").sum())
print(
    "Already downloaded:",
    (report_df["status"] == "already_downloaded").sum()
)
print("Failed:", (report_df["status"] == "failed").sum())

print("\nSuccess by label:")
print(
    report_df[
        report_df["status"].isin(["success", "already_downloaded"])
    ]["label"].value_counts()
)

print("\nDownload report:", REPORT)
print("Images folder:", OUTPUT)
