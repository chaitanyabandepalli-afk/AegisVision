import numpy as np
import pandas as pd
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

# Load standardized features
data = np.load(
    "data/processed/standardized_features.npz"
)

X = data["X"]
y = data["y"]
split = data["split"]

# Separate train, validation and test
X_train = X[split == "train"]
y_train = y[split == "train"]

X_val = X[split == "validation"]
y_val = y[split == "validation"]

X_test = X[split == "test"]
y_test = y[split == "test"]

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Test shape:", X_test.shape)

# Create model
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        max_iter=2000,
        random_state=42
    ))
])

print("\nTraining standardized Logistic Regression...")

model.fit(X_train, y_train)

# Validation evaluation
val_pred = model.predict(X_val)
val_prob = model.predict_proba(X_val)

classes = model.named_steps["classifier"].classes_
fake_index = list(classes).index("fake")

val_fake_prob = val_prob[:, fake_index]

print("\n========== VALIDATION RESULTS ==========")

print("Accuracy:", accuracy_score(y_val, val_pred))
print("Precision:", precision_score(
    y_val, val_pred, pos_label="fake"
))
print("Recall:", recall_score(
    y_val, val_pred, pos_label="fake"
))
print("F1 Score:", f1_score(
    y_val, val_pred, pos_label="fake"
))
print("ROC AUC:", roc_auc_score(
    y_val == "fake", val_fake_prob
))

print("\nConfusion Matrix [real, fake]:")
print(confusion_matrix(
    y_val,
    val_pred,
    labels=["real", "fake"]
))

# Final test evaluation
test_pred = model.predict(X_test)
test_prob = model.predict_proba(X_test)
test_fake_prob = test_prob[:, fake_index]

print("\n========== TEST RESULTS ==========")

print("Accuracy:", accuracy_score(y_test, test_pred))
print("Precision:", precision_score(
    y_test, test_pred, pos_label="fake"
))
print("Recall:", recall_score(
    y_test, test_pred, pos_label="fake"
))
print("F1 Score:", f1_score(
    y_test, test_pred, pos_label="fake"
))
print("ROC AUC:", roc_auc_score(
    y_test == "fake", test_fake_prob
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_pred
))

# Save standardized model
joblib.dump(
    model,
    "models/standardized_logistic_regression.joblib"
)

print("\nModel saved successfully!")