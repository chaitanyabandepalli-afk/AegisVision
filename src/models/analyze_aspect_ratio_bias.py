
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

# ----------------------------------------
# 1. Load original manifest
# ----------------------------------------

manifest = pd.read_csv("data/manifests/image_metadata.csv")

# ----------------------------------------
# 2. Extract aspect ratios directly
# ----------------------------------------

rows = []

print("Analyzing image aspect ratios...")

for _, row in manifest.iterrows():
    image_path = Path(row["file_path"])

    try:
        with Image.open(image_path) as image:
            width, height = image.size

        rows.append({
            "label": row["label"],
            "split": row["split"],
            "width": width,
            "height": height,
            "aspect_ratio": width / height
        })

    except Exception as error:
        print("Could not inspect:", image_path, error)

df = pd.DataFrame(rows)

print("Images analyzed:", len(df))

# ----------------------------------------
# 3. Aspect ratio statistics
# ----------------------------------------

print("\n========== ASPECT RATIO ANALYSIS ==========")

print(
    df.groupby("label")["aspect_ratio"]
    .describe()
    .round(3)
)

# ----------------------------------------
# 4. Square and non-square counts
# ----------------------------------------

df["is_square"] = (df["width"] == df["height"]).astype(int)

print("\nSquare/non-square counts by class:")
print(pd.crosstab(df["label"], df["is_square"]))

# ----------------------------------------
# 5. Distribution overlap
# ----------------------------------------

fake = df[df["label"] == "fake"]["aspect_ratio"]
real = df[df["label"] == "real"]["aspect_ratio"]

bins = 50
range_min = 0
range_max = 3

fake_hist, bin_edges = np.histogram(
    fake,
    bins=bins,
    range=(range_min, range_max),
    density=True
)

real_hist, _ = np.histogram(
    real,
    bins=bins,
    range=(range_min, range_max),
    density=True
)

overlap = np.sum(
    np.minimum(fake_hist, real_hist)
) * (bin_edges[1] - bin_edges[0])

print("\nApproximate distribution overlap:", round(overlap, 4))
print("0 means little overlap; 1 means identical distributions.")

# ----------------------------------------
# 6. Plot distributions
# ----------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(fake, bins=30, alpha=0.6, density=True, label="Fake")
plt.hist(real, bins=30, alpha=0.6, density=True, label="Real")

plt.xlabel("Aspect Ratio (width / height)")
plt.ylabel("Density")
plt.title("Real vs Fake Aspect Ratio Distribution")
plt.legend()
plt.grid(alpha=0.2)

Path("reports").mkdir(exist_ok=True)

plt.savefig(
    "reports/aspect_ratio_distribution.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print("\nPlot saved to reports/aspect_ratio_distribution.png")
