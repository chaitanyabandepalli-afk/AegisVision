
import cv2
import numpy as np
import pandas as pd

from pathlib import Path


# ----------------------------------------
# 1. Project paths and settings
# ----------------------------------------

ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = ROOT / "data/manifests/image_metadata.csv"
REPORT_PATH = ROOT / "reports/near_duplicate_audit.csv"

HAMMING_THRESHOLD = 6


# ----------------------------------------
# 2. Generate perceptual hash
# ----------------------------------------

def calculate_phash(image_path):

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")

    # Resize to a standard size
    image = cv2.resize(image, (32, 32))

    # Convert image into frequency information
    image = np.float32(image)

    dct = cv2.dct(image)

    # Extract the low-frequency 8x8 region
    low_frequency = dct[:8, :8].flatten()

    # Exclude the DC coefficient
    values = low_frequency[1:]

    median_value = np.median(values)

    # Convert frequency values into binary bits
    bits = values > median_value

    # Store bits as one integer
    phash = 0

    for index, bit in enumerate(bits):
        if bit:
            phash |= (1 << index)

    return phash


# ----------------------------------------
# 3. Hamming distance
# ----------------------------------------

def hamming_distance(hash1, hash2):

    return (hash1 ^ hash2).bit_count()


# ----------------------------------------
# 4. Load dataset
# ----------------------------------------

metadata = pd.read_csv(MANIFEST_PATH)

print("Loading image metadata...")

hashes = []

for _, row in metadata.iterrows():

    image_path = ROOT / row["file_path"]

    image_hash = calculate_phash(image_path)

    hashes.append(image_hash)


print(f"Images processed: {len(hashes)}")


# ----------------------------------------
# 5. Compare image pairs
# ----------------------------------------

print("Searching for near-duplicate images...")

duplicate_pairs = []

total_images = len(metadata)

for i in range(total_images):

    for j in range(i + 1, total_images):

        distance = hamming_distance(hashes[i], hashes[j])

        if distance <= HAMMING_THRESHOLD:

            row1 = metadata.iloc[i]
            row2 = metadata.iloc[j]

            split1 = row1.get("split", "unknown")
            split2 = row2.get("split", "unknown")

            duplicate_pairs.append({
                "image_1": row1["file_path"],
                "image_2": row2["file_path"],
                "label_1": row1["label"],
                "label_2": row2["label"],
                "split_1": split1,
                "split_2": split2,
                "hamming_distance": distance,
                "cross_split": split1 != split2,
                "label_conflict": row1["label"] != row2["label"]
            })


# ----------------------------------------
# 6. Save audit report
# ----------------------------------------

report_columns = [
    "image_1",
    "image_2",
    "label_1",
    "label_2",
    "split_1",
    "split_2",
    "hamming_distance",
    "cross_split",
    "label_conflict"
]

report = pd.DataFrame(
    duplicate_pairs,
    columns=report_columns
)

report = report.sort_values(
    by="hamming_distance"
) if not report.empty else report

REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

report.to_csv(REPORT_PATH, index=False)


# ----------------------------------------
# 7. Display results
# ----------------------------------------

print("\n========== NEAR-DUPLICATE AUDIT ==========")

print(f"Images scanned: {total_images}")
print(f"Suspicious image pairs: {len(report)}")

if not report.empty:

    print(
        "Cross-split pairs:",
        report["cross_split"].sum()
    )

    print(
        "Label-conflicting pairs:",
        report["label_conflict"].sum()
    )

    print("\nClosest matches:")

    print(
        report[
            ["image_1", "image_2", "hamming_distance"]
        ].head(10).to_string(index=False)
    )

else:

    print("No pairs found within the selected threshold.")

print(f"\nReport saved to: {REPORT_PATH}")
