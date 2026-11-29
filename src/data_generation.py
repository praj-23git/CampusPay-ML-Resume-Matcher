
import random
import pandas as pd
from pathlib import Path

# Make the dataset reproducible
random.seed(42)

job_roles = {
    "Data Scientist": {
        "skills": [
            "Python", "SQL", "Machine Learning",
            "Pandas", "NumPy", "Statistics",
            "TensorFlow", "Data Visualization"
        ],
        "qualification": "Bachelors in Computer Science"
    },

    "Data Analyst": {
        "skills": [
            "SQL", "Excel", "Python", "Power BI",
            "Tableau", "Statistics", "Data Visualization"
        ],
        "qualification": "Bachelors in Computer Science"
    },

    "Machine Learning Engineer": {
        "skills": [
            "Python", "Machine Learning", "TensorFlow",
            "PyTorch", "Scikit-learn", "Deep Learning",
            "SQL", "NLP"
        ],
        "qualification": "Bachelors in Computer Science"
    },

    "Python Developer": {
        "skills": [
            "Python", "Django", "Flask", "FastAPI",
            "SQL", "REST APIs", "Git", "OOP"
        ],
        "qualification": "Bachelors in Computer Science"
    },

    "Web Developer": {
        "skills": [
            "HTML", "CSS", "JavaScript", "React",
            "Node.js", "REST APIs", "Git", "SQL"
        ],
        "qualification": "Bachelors in Computer Science"
    },

    "Backend Developer": {
        "skills": [
            "Python", "Java", "Node.js", "SQL",
            "REST APIs", "Django", "Spring Boot", "Git"
        ],
        "qualification": "Bachelors in Computer Science"
    }
}

education_options = [
    "Bachelors in Computer Science",
    "Bachelors in Information Technology",
    "Bachelors in Electronics",
    "Masters in Computer Science",
    "Diploma in Computer Science"
]


def calculate_suitability(
    candidate_skills,
    required_skills,
    candidate_experience,
    required_experience,
    candidate_qualification,
    required_qualification
):
    matched_skills = set(candidate_skills) & set(required_skills)

    # Percentage of required skills matched
    skill_score = len(matched_skills) / len(required_skills)

    # Experience score, capped at 1
    if required_experience == 0:
        experience_score = 1
    else:
        experience_score = min(
            candidate_experience / required_experience, 1
        )

    # Simple qualification comparison
    qualification_score = int(
        candidate_qualification == required_qualification
    )

    # Weighted total score
    total_score = (
        0.60 * skill_score
        + 0.25 * experience_score
        + 0.15 * qualification_score
    )

    if total_score >= 0.75:
        label = "Suitable"
    elif total_score >= 0.45:
        label = "Partially Suitable"
    else:
        label = "Unsuitable"

    return round(total_score * 100, 2), label



def generate_dataset(number_of_records=1000):

    records = []

    for i in range(number_of_records):

        # Select a random job role
        job_role = random.choice(list(job_roles.keys()))

        role_skills = job_roles[job_role]["skills"]

        # Select required skills for this job
        required_skills = random.sample(
            role_skills,
            k=random.randint(3, min(6, len(role_skills)))
        )

        # Select candidate skills
        candidate_skills = random.sample(
            role_skills,
            k=random.randint(1, len(role_skills))
        )

        # Generate experience
        candidate_experience = random.randint(0, 6)
        required_experience = random.randint(1, 5)

        # Generate educational qualification
        candidate_qualification = random.choice(
            education_options
        )

        required_qualification = job_roles[job_role][
            "qualification"
        ]

        # Calculate label
        score, label = calculate_suitability(
            candidate_skills,
            required_skills,
            candidate_experience,
            required_experience,
            candidate_qualification,
            required_qualification
        )

        # Create resume text
        resume = (
            f"Candidate is applying for a {job_role} position. "
            f"Technical skills include {', '.join(candidate_skills)}. "
            f"Educational qualification: {candidate_qualification}. "
            f"Professional experience: {candidate_experience} years."
        )

        # Create job description text
        job_description = (
            f"We are hiring a {job_role}. "
            f"Required skills include {', '.join(required_skills)}. "
            f"Minimum experience required: {required_experience} years. "
            f"Required qualification: {required_qualification}."
        )

        records.append({
            "candidate_id": f"C{i + 1:04d}",
            "job_role": job_role,
            "resume": resume,
            "job_description": job_description,
            "candidate_skills": ", ".join(candidate_skills),
            "required_skills": ", ".join(required_skills),
            "candidate_experience": candidate_experience,
            "required_experience": required_experience,
            "candidate_qualification": candidate_qualification,
            "required_qualification": required_qualification,
            "rubric_score": score,
            "label": label
        })

    return pd.DataFrame(records)




if __name__ == "__main__":

    df = generate_dataset(1000)

    # Find project root directory
    project_root = Path(__file__).resolve().parent.parent

    # Save dataset
    output_path = project_root / "data" / "raw" / "resume_job_dataset.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_path, index=False)

    print("Dataset generated successfully!")
    print(f"Total records: {len(df)}")
    print(f"Saved to: {output_path}")

    print("\nLabel distribution:")
    print(df["label"].value_counts())

    print("\nFirst five records:")
    print(df.head())
