
from pathlib import Path
import pandas as pd
import requests

# Project paths
ROOT = Path(__file__).resolve().parents[2]

manifest_path = ROOT / "data" / "manifests" / "tigas_selected_5000.csv"
output_dir = ROOT / "data" / "raw" / "tigas" / "pilot"
pilot_manifest = ROOT / "data" / "manifests" / "tigas_pilot_download.csv"

REPO = "H1merka/TIGAS_dataset"
BASE_URL = f"https://huggingface.co/datasets/{REPO}/resolve/main/train/"

# Read selected images
df = pd.read_csv(manifest_path)

# Test only 5 rows for now
sample = df.head(5).copy()

output_dir.mkdir(parents=True, exist_ok=True)

results = []

session = requests.Session()

for index, row in sample.iterrows():
    image_path = str(row["image_path"]).replace("\\", "/")

    # Construct remote URL
    url = BASE_URL + image_path

    # Save with unique prefix to avoid filename collisions
    filename = f"{index}_{Path(image_path).name}"
    destination = output_dir / filename

    print(f"\nDownloading: {image_path}")

    try:
        response = session.get(url, timeout=60)

        if response.status_code == 200:
            destination.write_bytes(response.content)

            results.append({
                "image_path": image_path,
                "label": row["label"],
                "download_status": "success",
                "http_status": response.status_code,
                "local_path": str(destination.relative_to(ROOT))
            })

            print("Success:", filename, "Bytes:", len(response.content))

        else:
            results.append({
                "image_path": image_path,
                "label": row["label"],
                "download_status": "failed",
                "http_status": response.status_code,
                "local_path": ""
            })

            print("Failed HTTP:", response.status_code)

    except Exception as error:
        results.append({
            "image_path": image_path,
            "label": row["label"],
            "download_status": "failed",
            "http_status": "",
            "local_path": ""
        })

        print("Error:", error)

pd.DataFrame(results).to_csv(pilot_manifest, index=False)

print("\nPilot test finished.")
print("Successful:", sum(r["download_status"] == "success" for r in results))
print("Failed:", sum(r["download_status"] == "failed" for r in results))
print("Pilot folder:", output_dir)
print("Result CSV:", pilot_manifest)
