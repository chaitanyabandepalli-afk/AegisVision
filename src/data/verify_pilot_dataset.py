
from pathlib import Path
from PIL import Image
from collections import Counter
import csv
import hashlib

real_dir = Path("data/raw/real/tiny_genimage")
ai_dir = Path("data/raw/ai/tiny_genimage")

manifest = Path("data/manifests/image_metadata.csv")

real_files = list(real_dir.glob("*"))
ai_files = list(ai_dir.glob("*"))

print("========== FOLDER COUNTS ==========")
print("Real images:", len(real_files))
print("AI images:", len(ai_files))

rows = []

with open(manifest, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    rows = list(reader)

print("\n========== METADATA ==========")
print("CSV records:", len(rows))

valid_images = 0
corrupted_images = 0
missing_images = 0
hash_mismatches = 0

hashes = set()
duplicate_images = 0

generators = Counter()
labels = Counter()

for row in rows:

    path = Path(row["file_path"])

    labels[row["label"]] += 1
    generators[row["generator"]] += 1

    if not path.exists():
        missing_images += 1
        continue

    try:
        with Image.open(path) as img:
            img.verify()

        with Image.open(path) as img:
            width, height = img.size

        actual_hash = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()

        if actual_hash != row["sha256"]:
            hash_mismatches += 1

        if actual_hash in hashes:
            duplicate_images += 1

        hashes.add(actual_hash)
        valid_images += 1

    except Exception:
        corrupted_images += 1

print("\n========== IMAGE VALIDATION ==========")
print("Valid images:", valid_images)
print("Corrupted images:", corrupted_images)
print("Missing images:", missing_images)
print("Hash mismatches:", hash_mismatches)
print("Duplicate images:", duplicate_images)

print("\n========== LABEL DISTRIBUTION ==========")
print(labels)

print("\n========== GENERATOR DISTRIBUTION ==========")
print(generators)

if (
    len(real_files) == 500
    and len(ai_files) == 500
    and len(rows) == 1000
    and valid_images == 1000
    and corrupted_images == 0
    and missing_images == 0
    and hash_mismatches == 0
    and duplicate_images == 0
):
    print("\nPILOT DATASET VERIFICATION PASSED!")
else:
    print("\nVERIFICATION NEEDS ATTENTION.")
