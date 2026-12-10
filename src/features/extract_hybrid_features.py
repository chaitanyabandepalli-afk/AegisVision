
import numpy as np
from pathlib import Path

# ----------------------------------------
# 1. Load baseline and residual features
# ----------------------------------------

baseline = np.load(
    "data/processed/baseline_features.npz"
)

residual = np.load(
    "data/processed/residual_features.npz"
)

X_train_base = baseline["X_train"]
X_val_base = baseline["X_val"]

X_train_res = residual["X_train"]
X_val_res = residual["X_val"]

y_train_base = baseline["y_train"]
y_val_base = baseline["y_val"]

y_train_res = residual["y_train"]
y_val_res = residual["y_val"]

# ----------------------------------------
# 2. Verify feature alignment and labels
# ----------------------------------------

assert np.array_equal(y_train_base, y_train_res), \
    "Training labels do not match!"

assert np.array_equal(y_val_base, y_val_res), \
    "Validation labels do not match!"

assert X_train_base.shape[0] == X_train_res.shape[0], \
    "Training image counts do not match!"

assert X_val_base.shape[0] == X_val_res.shape[0], \
    "Validation image counts do not match!"

# ----------------------------------------
# 3. Combine features
# ----------------------------------------

X_train_hybrid = np.concatenate(
    [X_train_base, X_train_res],
    axis=1
)

X_val_hybrid = np.concatenate(
    [X_val_base, X_val_res],
    axis=1
)

# ----------------------------------------
# 4. Save hybrid features
# ----------------------------------------

Path("data/processed").mkdir(
    parents=True,
    exist_ok=True
)

np.savez_compressed(
    "data/processed/hybrid_features.npz",
    X_train=X_train_hybrid,
    y_train=y_train_base,
    X_val=X_val_hybrid,
    y_val=y_val_base
)

# ----------------------------------------
# 5. Display report
# ----------------------------------------

print("\n========== HYBRID FEATURE REPORT ==========")

print("Baseline features:", X_train_base.shape[1])
print("Residual features:", X_train_res.shape[1])

print("Total hybrid features:", X_train_hybrid.shape[1])

print("Training shape:", X_train_hybrid.shape)
print("Validation shape:", X_val_hybrid.shape)

print("\nHybrid features saved successfully!")
