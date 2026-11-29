

import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay

df = pd.read_csv("data/processed/processed_dataset.csv")

features = ["skill_match", "experience_match", "qualification_match", "text_similarity"]
X = df[features]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

models = {
    "Dummy Classifier": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced"),
    "SVM": SVC(kernel="rbf", class_weight="balanced")
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions, average="macro", zero_division=0),
        "Recall": recall_score(y_test, predictions, average="macro", zero_division=0),
        "F1 Score": f1_score(y_test, predictions, average="macro", zero_division=0)
    })

results_df = pd.DataFrame(results).sort_values("F1 Score", ascending=False)

Path("reports").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)

results_df.to_csv("reports/model_comparison.csv", index=False)

best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]
predictions = best_model.predict(X_test)

joblib.dump(
    {"model": best_model, "feature_columns": features},
    "models/best_model.pkl"
)

test_results = df.loc[X_test.index].copy()
test_results["actual_label"] = y_test
test_results["predicted_label"] = predictions
test_results.to_csv("reports/test_predictions.csv", index=False)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nBEST MODEL:", best_name)
print("\nCLASSIFICATION REPORT")
print(classification_report(y_test, predictions, zero_division=0))

ConfusionMatrixDisplay.from_predictions(y_test, predictions, cmap="Blues")
plt.title(f"Confusion Matrix - {best_name}")
plt.tight_layout()
plt.savefig("reports/confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.close()

print("\nModel comparison saved.")
print("Test predictions saved.")
print("Confusion matrix saved.")
print("Best model saved.")
