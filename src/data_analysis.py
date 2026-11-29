
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent

data_path = project_root / "data" / "raw" / "resume_job_dataset.csv"

df = pd.read_csv(data_path)

print("Dataset loaded successfully!")
print("Total records:", len(df))



print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())



def calculate_skill_coverage(row):

    candidate_skills = set(
        row["candidate_skills"].split(", ")
    )

    required_skills = set(
        row["required_skills"].split(", ")
    )

    matched = candidate_skills.intersection(required_skills)

    return len(matched) / len(required_skills) * 100


df["skill_coverage"] = df.apply(
    calculate_skill_coverage,
    axis=1
)

# Check whether qualifications match
df["qualification_match"] = (
    df["candidate_qualification"]
    == df["required_qualification"]
)

# Create folder for graphs
output_dir = project_root / "reports" / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")



plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="label",
    order=[
        "Suitable",
        "Partially Suitable",
        "Unsuitable"
    ]
)

plt.title("Distribution of Candidate Suitability")
plt.xlabel("Suitability Category")
plt.ylabel("Number of Candidates")

plt.tight_layout()
plt.savefig(
    output_dir / "01_suitability_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()



plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    y="job_role",
    order=df["job_role"].value_counts().index
)

plt.title("Candidate Distribution Across Job Roles")
plt.xlabel("Number of Candidates")
plt.ylabel("Job Role")

plt.tight_layout()
plt.savefig(
    output_dir / "02_job_role_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()



plt.figure(figsize=(8, 5))

sns.histplot(
    data=df,
    x="candidate_experience",
    bins=7,
    kde=True
)

plt.title("Distribution of Candidate Experience")
plt.xlabel("Years of Experience")
plt.ylabel("Number of Candidates")

plt.tight_layout()
plt.savefig(
    output_dir / "03_experience_distribution.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()



plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="skill_coverage",
    y="rubric_score",
    hue="label"
)

plt.title("Skill Coverage vs Suitability Score")
plt.xlabel("Required Skills Matched (%)")
plt.ylabel("Suitability Score")

plt.tight_layout()
plt.savefig(
    output_dir / "04_skill_coverage.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()



plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="qualification_match",
    y="rubric_score"
)

plt.title("Qualification Match vs Average Suitability Score")
plt.xlabel("Qualification Match (False / True)")
plt.ylabel("Average Suitability Score")

plt.tight_layout()
plt.savefig(
    output_dir / "05_qualification_analysis.png",
    dpi=300,
    bbox_inches="tight"
)
plt.close()



print("\n========== EDA FINDINGS ==========")

print("\n1. Suitability Distribution:")
print(df["label"].value_counts())

print("\n2. Job Role Distribution:")
print(df["job_role"].value_counts())

print("\n3. Experience Statistics:")
print(df["candidate_experience"].describe())

print("\n4. Average Skill Coverage:")
print(round(df["skill_coverage"].mean(), 2), "%")

print("\n5. Average Score by Qualification Match:")
print(
    df.groupby("qualification_match")["rubric_score"].mean()
)

print("\nEDA completed successfully!")

print("\nGraphs saved inside:", output_dir)
