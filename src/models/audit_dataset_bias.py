
import pandas as pd
from pathlib import Path

# Load dataset metadata
df = pd.read_csv(
    "data/manifests/image_metadata.csv"
)

# Extract file extension
df["extension"] = (
    df["file_path"]
    .apply(lambda path: Path(path).suffix.lower())
)

print("\n========== IMAGE FORMAT DISTRIBUTION ==========")

print(
    pd.crosstab(
        df["label"],
        df["extension"]
    )
)

print("\n========== IMAGE FORMAT PERCENTAGES ==========")

print(
    pd.crosstab(
        df["label"],
        df["extension"],
        normalize="index"
    ).round(3)
)

# Examine validation split separately
val_df = df[df["split"] == "validation"]

print("\n========== VALIDATION FORMAT DISTRIBUTION ==========")

print(
    pd.crosstab(
        val_df["label"],
        val_df["extension"]
    )
)

print("\nDataset format audit completed!")
