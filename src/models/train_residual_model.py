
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

# ----------------------------------------
# 1. Load residual features
# ----------------------------------------

data = np.load("data/processed/residual_features.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

# ----------------------------------------
# 2. Create the ML model
# ----------------------------------------

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

# ----------------------------------------
# 3. Train the model
# ----------------------------------------

print("\nTraining residual Logistic Regression model...")

model.fit(X_train, y_train)

print("Training completed!")

# ----------------------------------------
# 4. Make predictions
# ----------------------------------------

y_pred = model.predict(X_val)
y_prob = model.predict_proba(X_val)[:, 1]

# ----------------------------------------
# 5. Evaluate the model
# ----------------------------------------

accuracy = accuracy_score(y_val, y_pred)
precision = precision_score(
    y_val, y_pred, pos_label="fake", zero_division=0
)

recall = recall_score(
    y_val, y_pred, pos_label="fake", zero_division=0
)

f1 = f1_score(
    y_val, y_pred, pos_label="fake", zero_division=0
)
auc = roc_auc_score(y_val, y_prob)

print("\n========== RESIDUAL MODEL REPORT ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC AUC:   {auc:.4f}")

print("\nConfusion Matrix:")

print("\nClassification Report:")

print(classification_report(
    y_val,
    y_pred,
    labels=["real", "fake"],
    target_names=["Real", "AI-generated"],
    zero_division=0
))

# ----------------------------------------
# 6. Save the trained model
# ----------------------------------------

joblib.dump(
    model,
    "models/residual_logistic_regression.joblib"
)

print("\nResidual model saved successfully!")
