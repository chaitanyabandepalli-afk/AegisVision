
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# ---------------------------------------
# 1. Project paths
# ---------------------------------------

ROOT = Path(__file__).resolve().parents[2]

REPORT_PATH = ROOT / "reports"
REPORT_PATH.mkdir(parents=True, exist_ok=True)

comparison = pd.read_csv(
    REPORT_PATH / "feature_experiment_comparison.csv"
)

# ---------------------------------------
# 2. Model metric comparison
# ---------------------------------------

metrics = ["Accuracy", "Precision", "Recall", "F1 Score"]

comparison.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(10, 6)
)

plt.title("Performance Comparison of AI Image Detection Models")
plt.xlabel("Model")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "model_metrics_comparison.png",
    dpi=300
)

plt.show()
plt.close()

# ---------------------------------------
# 3. ROC AUC comparison
# ---------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    comparison["Model"],
    comparison["ROC AUC"]
)

plt.title("ROC AUC Comparison")
plt.xlabel("Model")
plt.ylabel("ROC AUC")
plt.ylim(0, 1)
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "roc_auc_comparison.png",
    dpi=300
)

plt.show()
plt.close()

# ---------------------------------------
# 4. Confusion matrices
# ---------------------------------------

experiments = {
    "Baseline": {
        "features": "baseline_features.npz",
        "model": "baseline_logistic_regression.joblib"
    },
    "Residual": {
        "features": "residual_features.npz",
        "model": "residual_logistic_regression.joblib"
    },
    "Hybrid": {
        "features": "hybrid_features.npz",
        "model": "hybrid_logistic_regression.joblib"
    }
}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, (name, paths) in zip(axes, experiments.items()):

    data = np.load(
        ROOT / "data/processed" / paths["features"],
        allow_pickle=True
    )

    X_val = data["X_val"]
    y_val = data["y_val"]

    model = joblib.load(
        ROOT / "models" / paths["model"]
    )

    # Convert labels if model uses numeric classes
    if set(model.classes_) == {0, 1}:
        y_true = (y_val == "fake").astype(int)
        fake_label = 1
        real_label = 0
    else:
        y_true = y_val
        fake_label = "fake"
        real_label = "real"

    y_pred = model.predict(X_val)

    # Display in consistent order: Real, Fake
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[real_label, fake_label]
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Real", "AI-generated"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(f"{name} Model")

plt.suptitle("Confusion Matrix Comparison")
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "confusion_matrix_comparison.png",
    dpi=300
)

plt.show()
plt.close()

print("\nAll visualization files saved successfully!")
print("Location:", REPORT_PATH)
