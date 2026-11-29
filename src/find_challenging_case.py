
import pandas as pd

df = pd.read_csv("reports/test_predictions.csv")

correct = df[df["actual_label"] == df["predicted_label"]].copy()

correct["boundary_distance"] = correct["rubric_score"].apply(
    lambda score: min(abs(score - 45), abs(score - 75))
)

case = correct.sort_values("boundary_distance").head(1)

print("\nCHALLENGING CASE")
print(case[[
    "candidate_id",
    "job_role",
    "rubric_score",
    "skill_match",
    "experience_match",
    "qualification_match",
    "text_similarity",
    "actual_label",
    "predicted_label"
]].to_string(index=False))
