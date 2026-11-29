
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("reports/test_predictions.csv")

actual = df["actual_label"]
predicted = df["predicted_label"]

print("\nMODEL EVALUATION")
print("Accuracy:", round(accuracy_score(actual, predicted), 4))
print("Precision:", round(precision_score(actual, predicted, average="macro", zero_division=0), 4))
print("Recall:", round(recall_score(actual, predicted, average="macro", zero_division=0), 4))
print("F1 Score:", round(f1_score(actual, predicted, average="macro", zero_division=0), 4))

errors = df[df["actual_label"] != df["predicted_label"]]

print("\nTOTAL TEST RECORDS:", len(df))
print("INCORRECT PREDICTIONS:", len(errors))
print("CORRECT PREDICTIONS:", len(df) - len(errors))

print("\nERROR ANALYSIS")
print(errors[["job_role", "actual_label", "predicted_label", "skill_match", "experience_match", "qualification_match", "text_similarity"]].head(10).to_string(index=False))

Path("reports").mkdir(exist_ok=True)
errors.to_csv("reports/error_analysis.csv", index=False)

print("\nError analysis saved to reports/error_analysis.csv")
