
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

MANIFEST = ROOT / "data/manifests/image_metadata.csv"

df = pd.read_csv(MANIFEST)

print("\n========== CURRENT DATASET SOURCE AUDIT ==========")

print("Total images:", len(df))

print("\nLabel distribution:")
print(df["label"].value_counts())

print("\nSource distribution:")
print(df["source"].value_counts(dropna=False))

print("\nGenerator distribution:")
print(df["generator"].value_counts(dropna=False))

print("\nSource x Label:")
print(pd.crosstab(df["source"], df["label"]))

print("\nGenerator x Label:")
print(pd.crosstab(df["generator"], df["label"]))

print("\nSplit x Label:")
print(pd.crosstab(df["split"], df["label"]))

print("\nUnique sources:", df["source"].nunique())
print("Unique generators:", df["generator"].nunique())

print("\n========== AUDIT COMPLETE ==========")
