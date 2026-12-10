
from datasets import load_dataset, Image as HFImage
from PIL import Image
from pathlib import Path
from io import BytesIO
import hashlib
import csv

# --------------------------------
# 1. Dataset settings
# --------------------------------

DATASET_NAME = "TheKernel01/Tiny-GenImage"

REAL_LIMIT = 500
FAKE_LIMIT = 500

LICENSE = "CC BY-NC-SA 4.0"

real_dir = Path("data/raw/real/tiny_genimage")
fake_dir = Path("data/raw/ai/tiny_genimage")

manifest_path = Path("data/manifests/image_metadata.csv")

real_dir.mkdir(parents=True, exist_ok=True)
fake_dir.mkdir(parents=True, exist_ok=True)
manifest_path.parent.mkdir(parents=True, exist_ok=True)

# Prevent accidental duplicate collection
if any(real_dir.iterdir()) or any(fake_dir.iterdir()):
    raise RuntimeError(
        "Collection folders are not empty. "
        "Check existing files before running again."
    )

# --------------------------------
# 2. Connect to dataset
# --------------------------------

print("Connecting to Tiny-GenImage...")

dataset = load_dataset(
    DATASET_NAME,
    split="train",
    streaming=True
)

# Preserve the original encoded image bytes
dataset = dataset.cast_column(
    "image",
    HFImage(decode=False)
)

label_feature = dataset.features["label"]
generator_feature = dataset.features["generator"]

# Shuffle for a more representative sample
dataset = dataset.shuffle(
    seed=42,
    buffer_size=2000
)

print("Dataset connected!")
print("Starting image collection...")

# --------------------------------
# 3. Collection counters
# --------------------------------

real_count = 0
fake_count = 0

seen_hashes = set()

extension_map = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "TIFF": ".tiff"
}

# --------------------------------
# 4. Save images and metadata
# --------------------------------

with open(
    manifest_path,
    "w",
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=[
            "image_id",
            "file_path",
            "label",
            "source",
            "generator",
            "width",
            "height",
            "split",
            "license",
            "sha256"
        ]
    )

    writer.writeheader()

    try:
        for item in dataset:

            label = label_feature.int2str(item["label"])
            generator = generator_feature.int2str(
                item["generator"]
            )

            label = label.lower()

            if label == "real":
                if real_count >= REAL_LIMIT:
                    if fake_count >= FAKE_LIMIT:
                        break
                    continue

                destination = real_dir
                count = real_count + 1
                image_id = f"REAL_{count:04d}"

            elif label == "fake":
                if fake_count >= FAKE_LIMIT:
                    if real_count >= REAL_LIMIT:
                        break
                    continue

                destination = fake_dir
                count = fake_count + 1
                image_id = f"FAKE_{count:04d}"

            else:
                print("Unknown label skipped:", label)
                continue

            image_data = item["image"]
            raw_bytes = image_data.get("bytes")

            if not raw_bytes:
                print("Image bytes missing. Skipping.")
                continue

            image_hash = hashlib.sha256(raw_bytes).hexdigest()

            if image_hash in seen_hashes:
                print("Duplicate image skipped.")
                continue

            # Read dimensions and original image format
            with Image.open(BytesIO(raw_bytes)) as img:
                width, height = img.size
                image_format = img.format

            extension = extension_map.get(image_format)

            if extension is None:
                print("Unsupported format:", image_format)
                continue

            image_path = destination / (
                image_id + extension
            )

            # Save original bytes without re-encoding
            image_path.write_bytes(raw_bytes)

            seen_hashes.add(image_hash)

            if label == "real":
                real_count += 1
            else:
                fake_count += 1

            writer.writerow({
                "image_id": image_id,
                "file_path": str(image_path),
                "label": label,
                "source": DATASET_NAME,
                "generator": generator,
                "width": width,
                "height": height,
                "split": "train",
                "license": LICENSE,
                "sha256": image_hash
            })

            csv_file.flush()

            print(
                f"Real: {real_count}/{REAL_LIMIT} | "
                f"AI: {fake_count}/{FAKE_LIMIT}"
            )

            if real_count >= REAL_LIMIT and fake_count >= FAKE_LIMIT:
                break

    except Exception as error:
        print("\nCollection interrupted:", error)
        print("Already collected images and metadata are retained.")

# --------------------------------
# 5. Final report
# --------------------------------

print("\n========== COLLECTION REPORT ==========")
print("Real images:", real_count)
print("AI images:", fake_count)
print("Total images:", real_count + fake_count)
print("Metadata file:", manifest_path)

if real_count == REAL_LIMIT and fake_count == FAKE_LIMIT:
    print("PILOT DATASET COLLECTION SUCCESSFUL!")
else:
    print("Collection incomplete. Check the network and counts.")
