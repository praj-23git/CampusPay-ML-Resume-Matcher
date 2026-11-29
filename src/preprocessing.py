
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

data_path = Path("data/raw/resume_job_dataset.csv")
df = pd.read_csv(data_path)


def extract_skills(skill_text):
    if pd.isna(skill_text):
        return set()

    return {
        skill.strip().lower()
        for skill in skill_text.split(",")
        if skill.strip()
    }


def calculate_skill_match(row):
    candidate_skills = extract_skills(row["candidate_skills"])
    required_skills = extract_skills(row["required_skills"])

    if not required_skills:
        return 0

    matched_skills = candidate_skills.intersection(required_skills)

    return len(matched_skills) / len(required_skills)


def calculate_experience_match(row):
    required = row["required_experience"]
    candidate = row["candidate_experience"]

    if required <= 0:
        return 1

    return min(candidate / required, 1)


def calculate_qualification_match(row):
    candidate = str(row["candidate_qualification"]).lower().strip()
    required = str(row["required_qualification"]).lower().strip()

    return int(candidate == required)


df["skill_match"] = df.apply(calculate_skill_match, axis=1)

df["experience_match"] = df.apply(
    calculate_experience_match, axis=1
)

df["qualification_match"] = df.apply(
    calculate_qualification_match, axis=1
)

vectorizer = TfidfVectorizer(stop_words="english")

resume_text = df["resume"].fillna("")
job_text = df["job_description"].fillna("")

combined_text = resume_text + " " + job_text

vectorizer.fit(combined_text)

resume_matrix = vectorizer.transform(resume_text)
job_matrix = vectorizer.transform(job_text)

df["text_similarity"] = [
    cosine_similarity(resume_matrix[i], job_matrix[i])[0][0]
    for i in range(len(df))
]

feature_columns = [
    "skill_match",
    "experience_match",
    "qualification_match",
    "text_similarity"
]

X = df[feature_columns]
y = df["label"]

output_path = Path("data/processed/processed_dataset.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("\nFeature extraction completed!")

print("\nFeatures used for training:")
print(X.head())

print("\nTarget labels:")
print(y.head())

print("\nFeature dataset shape:", X.shape)
print("Target dataset shape:", y.shape)

print("\nProcessed dataset saved to:", output_path)
