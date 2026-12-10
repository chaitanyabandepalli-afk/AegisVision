
import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load image metadata
csv_path = "data/manifests/image_metadata.csv"

df = pd.read_csv(csv_path)

print("Original dataset:", len(df))

# 2. Create a combined group for stratification
# This preserves the approximate distribution of
# both labels and AI generators.

df["stratify_group"] = (
    df["label"].astype(str)
    + "_"
    + df["generator"].astype(str)
)

# 3. Separate training data (70%) and temporary data (30%)
train_df, temp_df = train_test_split(
    df,
    test_size=0.30,
    random_state=42,
    stratify=df["stratify_group"]
)

# 4. Divide temporary data equally:
# 15% validation and 15% testing

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=42,
    stratify=temp_df["stratify_group"]
)

# 5. Assign split names
train_df["split"] = "train"
val_df["split"] = "validation"
test_df["split"] = "test"

# 6. Combine all records
final_df = pd.concat(
    [train_df, val_df, test_df],
    ignore_index=True
)

# Remove temporary helper column
final_df.drop(
    columns=["stratify_group"],
    inplace=True
)

# 7. Save updated metadata
final_df.to_csv(csv_path, index=False)

# 8. Display results
print("\n========== DATASET SPLIT ==========")

print("Training:", len(train_df))
print("Validation:", len(val_df))
print("Testing:", len(test_df))
print("Total:", len(final_df))

print("\n========== LABEL DISTRIBUTION ==========")

print(
    final_df.groupby(["split", "label"]).size()
)

print("\n========== GENERATOR DISTRIBUTION ==========")

print(
    final_df.groupby(["split", "generator"]).size()
)

print("\nDataset split saved successfully!")
