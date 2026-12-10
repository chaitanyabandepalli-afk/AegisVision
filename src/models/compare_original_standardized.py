
import pandas as pd

results = [
    {
        "Experiment": "Original Baseline",
        "Validation Accuracy": 0.64,
        "Validation ROC-AUC": 0.6903
    },
    {
        "Experiment": "Original Hybrid",
        "Validation Accuracy": 0.76,
        "Validation ROC-AUC": 0.7687
    },
    {
        "Experiment": "Standardized Baseline",
        "Validation Accuracy": 0.64,
        "Validation ROC-AUC": 0.687822
    },
    {
        "Experiment": "Standardized Residual",
        "Validation Accuracy": 0.68,
        "Validation ROC-AUC": 0.674489
    },
    {
        "Experiment": "Standardized Hybrid",
        "Validation Accuracy": 0.766667,
        "Validation ROC-AUC": 0.770489
    }
]

df = pd.DataFrame(results)

print("\n========== EXPERIMENT SUMMARY ==========")
print(df.to_string(index=False))

df.to_csv(
    "reports/experiment_summary.csv",
    index=False
)

print("\nExperiment summary saved!")
