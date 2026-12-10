
import numpy as np
import joblib

from pathlib import Path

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


# -----------------------------------------
# 1. Load extracted features
# -----------------------------------------

data = np.load(
    "data/processed/baseline_features.npz"
)

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)


# -----------------------------------------
# 2. Convert labels into numbers
# -----------------------------------------

# Real = 0
# Fake = 1

y_train = (y_train == "fake").astype(int)
y_val = (y_val == "fake").astype(int)


# -----------------------------------------
# 3. Create the ML pipeline
# -----------------------------------------

model = Pipeline([

    # Standardize numerical features
    ("scaler", StandardScaler()),

    # Logistic Regression classifier
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))

])


# -----------------------------------------
# 4. Train the model
# -----------------------------------------

print("\nTraining Logistic Regression...")

model.fit(X_train, y_train)

print("Training completed!")


# -----------------------------------------
# 5. Predict validation images
# -----------------------------------------

y_pred = model.predict(X_val)

y_probability = model.predict_proba(X_val)[:, 1]


# -----------------------------------------
# 6. Evaluate model performance
# -----------------------------------------

accuracy = accuracy_score(y_val, y_pred)

precision = precision_score(y_val, y_pred)

recall = recall_score(y_val, y_pred)

f1 = f1_score(y_val, y_pred)

auc = roc_auc_score(y_val, y_probability)


# -----------------------------------------
# 7. Display evaluation results
# -----------------------------------------

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")
print(f"ROC AUC  : {auc:.4f}")


# -----------------------------------------
# 8. Confusion matrix
# -----------------------------------------

cm = confusion_matrix(
    y_val,
    y_pred,
    labels=[0, 1]
)

print("\n========== CONFUSION MATRIX ==========")

print("Rows = Actual, Columns = Predicted")
print("Order: Real (0), Fake (1)")

print(cm)


# -----------------------------------------
# 9. Detailed classification report
# -----------------------------------------

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_val,
        y_pred,
        target_names=["Real", "AI Generated"]
    )
)


# -----------------------------------------
# 10. Save trained model
# -----------------------------------------

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)

model_path = model_dir / "baseline_logistic_regression.joblib"

joblib.dump(model, model_path)

print("\nModel saved at:", model_path)

print("\nFIRST ML MODEL TRAINED SUCCESSFULLY!")
