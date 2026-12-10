
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# 1. Load hybrid features
data = np.load("data/processed/hybrid_features.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# 2. Create model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

# 3. Train model
print("\nTraining hybrid Logistic Regression model...")

model.fit(X_train, y_train)

print("Training completed!")

# 4. Predictions
y_pred = model.predict(X_val)
fake_index = list(model.classes_).index("fake")

y_prob_fake = model.predict_proba(X_val)[:, fake_index]

auc = roc_auc_score(
    y_val == "fake",
    y_prob_fake
)

print(f"ROC AUC:   {auc:.4f}")

print(f"Precision: {precision_score(y_val, y_pred, pos_label='fake'):.4f}")

print(f"Recall:    {recall_score(y_val, y_pred, pos_label='fake'):.4f}")

print(f"F1 Score:  {f1_score(y_val, y_pred, pos_label='fake'):.4f}")
print(f"ROC AUC:   {roc_auc_score(y_val == 'fake', y_prob_fake):.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred, labels=["real", "fake"]))

print("\nClassification Report:")
print(classification_report(
    y_val,
    y_pred,
    labels=["real", "fake"],
    target_names=["Real", "AI-generated"]
))

# 6. Save model
joblib.dump(
    model,
    "models/hybrid_logistic_regression.joblib"
)

print("\nHybrid model saved successfully!")
