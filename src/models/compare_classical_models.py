
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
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

# Convert labels into numbers
# Real = 0, Fake = 1

y_train = (y_train == "fake").astype(int)
y_val = (y_val == "fake").astype(int)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)


# -----------------------------------------
# 2. Define Random Forest
# -----------------------------------------

random_forest = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)


# -----------------------------------------
# 3. Define SVM
# -----------------------------------------

svm_model = Pipeline([

    ("scaler", StandardScaler()),

    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        probability=True,
        random_state=42
    ))

])


# -----------------------------------------
# 4. Store models for comparison
# -----------------------------------------

models = {
    "Random Forest": random_forest,
    "SVM": svm_model
}

results = []

model_dir = Path("models")
model_dir.mkdir(exist_ok=True)


# -----------------------------------------
# 5. Train and evaluate each model
# -----------------------------------------

for model_name, model in models.items():

    print("\n================================")
    print("Training:", model_name)
    print("================================")

    # Train
    model.fit(X_train, y_train)

    print("Training completed!")

    # Predict
    y_pred = model.predict(X_val)

    # Probability of AI-generated class
    y_probability = model.predict_proba(X_val)[:, 1]

    # Calculate metrics
    accuracy = accuracy_score(y_val, y_pred)

    precision = precision_score(
        y_val, y_pred, zero_division=0
    )

    recall = recall_score(
        y_val, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred, zero_division=0
    )

    auc = roc_auc_score(y_val, y_probability)

    # Confusion matrix
    cm = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    )

    print("\nMODEL PERFORMANCE")

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")
    print(f"ROC AUC  : {auc:.4f}")

    print("\nConfusion Matrix")
    print(cm)

    # Save model
    filename = (
        model_name.lower().replace(" ", "_")
        + ".joblib"
    )

    joblib.dump(
        model,
        model_dir / filename
    )

    print("\nSaved:", model_dir / filename)

    # Store results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc
    })


# -----------------------------------------
# 6. Add our existing Logistic Regression
# -----------------------------------------

lr_model = joblib.load(
    model_dir / "baseline_logistic_regression.joblib"
)

lr_pred = lr_model.predict(X_val)

lr_probability = lr_model.predict_proba(X_val)[:, 1]

results.append({
    "Model": "Logistic Regression",
    "Accuracy": accuracy_score(y_val, lr_pred),
    "Precision": precision_score(
        y_val, lr_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_val, lr_pred, zero_division=0
    ),
    "F1 Score": f1_score(
        y_val, lr_pred, zero_division=0
    ),
    "ROC AUC": roc_auc_score(y_val, lr_probability)
})


# -----------------------------------------
# 7. Compare all three models
# -----------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC AUC",
    ascending=False
)

print("\n========== FINAL MODEL COMPARISON ==========")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# Save comparison
results_df.to_csv(
    "reports/classical_model_comparison.csv",
    index=False
)

print("\nComparison saved successfully!")
