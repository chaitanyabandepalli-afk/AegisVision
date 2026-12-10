
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "reports" / "file_resolution_bias_analysis.csv"
OUTPUT_DIR = ROOT / "reports" / "metadata_bias_plots"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT)

df["label_name"] = df["label"].map({
    0: "Real",
    1: "AI Generated"
})

df["file_size_mb"] = df["file_size_bytes"] / (1024 * 1024)
df["resolution_megapixels"] = df["pixel_count"] / 1_000_000

sns.set_theme(style="whitegrid")

features = [
    ("aspect_ratio", "Aspect Ratio"),
    ("file_size_mb", "File Size (MB)"),
    ("resolution_megapixels", "Resolution (Megapixels)"),
    ("width", "Image Width"),
    ("height", "Image Height")
]

for feature, title in features:

    plt.figure(figsize=(10, 6))

    sns.boxplot(
        data=df,
        x="label_name",
        y=feature,
        hue="dataset_source"
    )

    plt.title(f"{title}: Real vs AI Generated")
    plt.xlabel("Image Class")
    plt.ylabel(title)

    plt.tight_layout()

    filename = feature + "_bias.png"
    path = OUTPUT_DIR / filename

    plt.savefig(path, dpi=150)
    plt.close()

    print("Saved:", path)

print("\nAll metadata bias plots generated successfully.")
print("Output folder:", OUTPUT_DIR)
