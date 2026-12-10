
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

# ---------------------------------------
# 1. Project paths
# ---------------------------------------

ROOT = Path(__file__).resolve().parents[2]

FEATURE_PATH = ROOT / "data/processed/hybrid_features.npz"
MODEL_PATH = ROOT / "models/hybrid_logistic_regression.joblib"
REPORT_PATH = ROOT / "reports"

REPORT_PATH.mkdir(parents=True, exist_ok=True)

# ---------------------------------------
# 2. Load hybrid validation data
# ---------------------------------------

data = np.load(FEATURE_PATH, allow_pickle=True)

X_val = data["X_val"]
y_val = data["y_val"]

# ---------------------------------------
# 3. Load trained hybrid model
# ---------------------------------------

model = joblib.load(MODEL_PATH)

# ---------------------------------------
# 4. Calculate permutation importance
# ---------------------------------------

print("Calculating feature importance...")

fake_index = list(model.classes_).index("fake")
y_prob_fake = model.predict_proba(X_val)[:, fake_index]

def fake_roc_auc(estimator, X, y):
    fake_index = list(estimator.classes_).index("fake")
    probabilities = estimator.predict_proba(X)[:, fake_index]
    return roc_auc_score(y == "fake", probabilities)

importance = permutation_importance(
    model,
    X_val,
    y_val,
    scoring=fake_roc_auc,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

# ---------------------------------------
# 5. Create feature names
# ---------------------------------------

feature_names = (
    [f"Baseline_Feature_{i+1}" for i in range(84)]
    +
    [f"Residual_Feature_{i+1}" for i in range(40)]
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance_Mean": importance.importances_mean,
    "Importance_Std": importance.importances_std
})

importance_df = importance_df.sort_values(
    by="Importance_Mean",
    ascending=False
)

# ---------------------------------------
# 6. Save feature importance report
# ---------------------------------------

importance_df.to_csv(
    REPORT_PATH / "hybrid_feature_importance.csv",
    index=False
)

# ---------------------------------------
# 7. Display top 15 features
# ---------------------------------------

top_features = importance_df.head(15).sort_values(
    by="Importance_Mean"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance_Mean"],
    xerr=top_features["Importance_Std"]
)

plt.xlabel("Decrease in ROC AUC after shuffling")
plt.ylabel("Feature")
plt.title("Top 15 Hybrid Model Features")
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "top_feature_importance.png",
    dpi=300
)

plt.show()
plt.close()

# ---------------------------------------
# 8. Compare feature groups
# ---------------------------------------

importance_df["Feature_Group"] = importance_df["Feature"].apply(
    lambda name: "Baseline" if name.startswith("Baseline") else "Residual"
)

group_importance = importance_df.groupby(
    "Feature_Group"
)["Importance_Mean"].sum().reset_index()

group_importance.to_csv(
    REPORT_PATH / "feature_group_importance.csv",
    index=False
)

print("\nTop 15 important features:")
print(importance_df.head(15).to_string(index=False))

print("\nFeature group importance:")
print(group_importance.to_string(index=False))

print("\nFeature importance reports saved successfully!")
