
import re
import joblib
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = Path(__file__).resolve().parent.parent
model_data = joblib.load(BASE_DIR / "models" / "best_model.pkl")
model = model_data["model"]
feature_columns = model_data["feature_columns"]

skill_list = [
    "python", "java", "c", "c++", "c#", "javascript", "typescript",
    "sql", "r programming", "php", "ruby", "go", "rust",
    "machine learning", "deep learning", "artificial intelligence",
    "data analysis", "data analytics", "data science",
    "data visualization", "statistics", "natural language processing",
    "computer vision", "generative ai", "large language models",
    "excel", "power bi", "tableau", "matplotlib", "seaborn",
    "numpy", "pandas", "tensorflow", "pytorch", "scikit-learn",
    "html", "css", "react", "angular", "vue", "node.js",
    "express.js", "fastapi", "django", "flask", "spring boot",
    "rest api", "rest apis", "graphql",
    "mongodb", "mysql", "postgresql", "sqlite", "redis",
    "aws", "azure", "google cloud", "docker", "kubernetes",
    "git", "github", "linux", "jenkins", "ci/cd",
    "agile", "scrum", "jira", "data structures",
    "algorithms", "oop", "object oriented programming",
    "big data", "apache spark", "hadoop", "etl",
    "data engineering", "data warehousing"
]


def extract_resume_sections(text):
    sections = {
        "skills": [],
        "experience": [],
        "education": [],
        "projects": [],
        "certifications": [],
        "summary": [],
        "other": []
    }

    heading_patterns = {
        "skills": [
            "skills", "technical skills", "technical expertise",
            "core competencies", "key skills"
        ],
        "experience": [
            "experience", "work experience", "professional experience",
            "employment history", "professional background",
            "work history"
        ],
        "education": [
            "education", "educational qualifications",
            "academic qualifications", "academic background"
        ],
        "projects": [
            "projects", "academic projects", "personal projects",
            "project experience"
        ],
        "certifications": [
            "certifications", "certificates", "licenses"
        ],
        "summary": [
            "summary", "professional summary", "profile",
            "professional profile", "career profile",
            "profile summary", "career objective",
            "objective", "about me"
        ]
    }

    current_section = "other"

    for line in text.splitlines():
        cleaned_line = line.strip()
        normalized_line = re.sub(
            r"[^a-z0-9\s]", "", cleaned_line.lower()
        )
        normalized_line = re.sub(
            r"\s+", " ", normalized_line
        ).strip()

        matched_section = None

        for section, headings in heading_patterns.items():
            if normalized_line in headings:
                matched_section = section
                break

        if matched_section:
            current_section = matched_section
            continue

        if cleaned_line:
            sections[current_section].append(cleaned_line)

    return {
        section: " ".join(content)
        for section, content in sections.items()
    }


def extract_skills(text):
    text = text.lower()
    found = []

    for skill in skill_list:
        pattern = r"(?<!\w)" + re.escape(skill) + r"(?!\w)"

        if re.search(pattern, text):
            found.append(skill)

    return sorted(set(found))


def extract_experience(text):
    text = text.lower()

    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b"
    ]

    matches = []

    for pattern in patterns:
        matches.extend(re.findall(pattern, text))

    if matches:
        return max(float(value) for value in matches)

    return 0


def extract_qualification(text):
    text = text.lower().replace("'", "").replace("’", "")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    degree_patterns = [
        (r"\b(phd|doctor of philosophy)\b", "phd"),
        (r"\b(master of business administration|mba)\b", "master of business administration"),
        (r"\b(master of computer applications|mca)\b", "master of computer applications"),
        (r"\b(bachelor of computer applications|bca)\b", "bachelor of computer applications"),
        (r"\b(master of technology|m tech|mtech)\b", "master of technology"),
        (r"\b(bachelor of technology|b tech|btech)\b", "bachelor of technology"),
        (r"\b(master of engineering|m e|me)\b", "master of engineering"),
        (r"\b(bachelor of engineering|b e|be)\b", "bachelor of engineering"),
        (r"\b(master of science|m sc|msc)\b", "master of science"),
        (r"\b(bachelor of science|b sc|bsc)\b", "bachelor of science"),
        (r"\b(master of arts|m a|ma)\b", "master of arts"),
        (r"\b(bachelor of arts|b a|ba)\b", "bachelor of arts"),
        (r"\b(bachelor of computer science|bcs)\b", "bachelors degree"),
        (r"\b(bachelor of information technology)\b", "bachelors degree"),
        (r"\b(associate degree|associates degree)\b", "associate degree"),
        (r"\b(diploma|diploma course)\b", "diploma"),
        (r"\bmasters?( degree)?\b", "masters degree"),
        (r"\bbachelors?( degree)?\b", "bachelors degree")
    ]

    field_patterns = [
        (r"\b(computer science and engineering|computer science|cse|cs)\b", "computer science"),
        (r"\b(information technology|information tech|it)\b", "information technology"),
        (r"\b(artificial intelligence and machine learning|artificial intelligence|ai ml|aiml)\b", "artificial intelligence"),
        (r"\b(data science|data analytics)\b", "data science"),
        (r"\b(machine learning)\b", "machine learning"),
        (r"\b(electronics and communication engineering|electronics and communication|ece)\b", "electronics and communication"),
        (r"\b(electrical and electronics engineering|electrical engineering|eee)\b", "electrical engineering"),
        (r"\b(mechanical engineering|mechanical)\b", "mechanical engineering"),
        (r"\b(civil engineering|civil)\b", "civil engineering"),
        (r"\b(chemical engineering|chemical)\b", "chemical engineering"),
        (r"\b(business administration|management studies)\b", "business administration"),
        (r"\b(accounting and finance|commerce)\b", "commerce"),
        (r"\b(applied mathematics|mathematics)\b", "mathematics"),
        (r"\b(applied statistics|statistics)\b", "statistics"),
        (r"\b(applied physics|physics)\b", "physics"),
        (r"\b(applied chemistry|chemistry)\b", "chemistry"),
        (r"\b(biotechnology|bio technology)\b", "biotechnology"),
        (r"\b(biomedical engineering|biomedical)\b", "biomedical engineering"),
        (r"\b(automobile engineering|automotive engineering)\b", "automobile engineering"),
        (r"\b(aeronautical engineering|aerospace engineering)\b", "aerospace engineering"),
        (r"\b(architecture|architectural studies)\b", "architecture"),
        (r"\b(law|legal studies)\b", "law"),
        (r"\b(psychology)\b", "psychology"),
        (r"\b(economics)\b", "economics"),
        (r"\b(english literature|english)\b", "english")
    ]

    degree = None
    field = None

    for pattern, normalized_name in degree_patterns:
        if re.search(pattern, text):
            degree = normalized_name
            break

    for pattern, normalized_name in field_patterns:
        if re.search(pattern, text):
            field = normalized_name
            break

    if degree and field:
        return f"{degree} in {field}"

    if degree:
        return degree

    return "not specified"


def qualification_matches(candidate, required):
    if candidate == "not specified" or required == "not specified":
        return False

    bachelor_degrees = [
        "bachelors degree",
        "bachelor of engineering",
        "bachelor of technology",
        "bachelor of science",
        "bachelor of arts",
        "bachelor of computer applications"
    ]

    master_degrees = [
        "masters degree",
        "master of engineering",
        "master of technology",
        "master of science",
        "master of arts",
        "master of computer applications",
        "master of business administration"
    ]

    def get_level(qualification):
        for degree in bachelor_degrees:
            if qualification.startswith(degree):
                return "bachelor"

        for degree in master_degrees:
            if qualification.startswith(degree):
                return "master"

        if qualification.startswith("phd"):
            return "phd"

        if qualification.startswith("diploma"):
            return "diploma"

        if qualification.startswith("associate degree"):
            return "associate"

        return None

    def get_field(qualification):
        parts = qualification.split(" in ", 1)
        return parts[1].strip() if len(parts) == 2 else None

    candidate_level = get_level(candidate)
    required_level = get_level(required)

    candidate_field = get_field(candidate)
    required_field = get_field(required)

    if not candidate_level or not required_level:
        return False

    if candidate_field != required_field:
        return False

    if required_level == "bachelor" and required.startswith("bachelors degree"):
        return candidate_level == "bachelor"

    if required_level == "master" and required.startswith("masters degree"):
        return candidate_level == "master"

    return candidate == required


def predict(resume, job_description):
    sections = extract_resume_sections(resume)

    skill_text = " ".join([
        sections["skills"],
        sections["experience"],
        sections["projects"],
        sections["summary"],
        sections["certifications"]
    ])

    if not skill_text.strip():
        skill_text = resume

    experience_text = " ".join([
        sections["experience"],
        sections["summary"]
    ])

    if not experience_text.strip():
        experience_text = resume

    education_text = sections["education"] or resume

    candidate_skills = extract_skills(skill_text)
    required_skills = extract_skills(job_description)

    matched_skills = sorted(
        set(candidate_skills) & set(required_skills)
    )
    missing_skills = sorted(
        set(required_skills) - set(candidate_skills)
    )

    skill_match = (
        len(matched_skills) / len(required_skills)
        if required_skills else 0
    )

    candidate_experience = extract_experience(experience_text)
    required_experience = extract_experience(job_description)

    experience_match = (
        min(candidate_experience / required_experience, 1)
        if required_experience > 0 else 1
    )

    candidate_qualification = extract_qualification(education_text)
    required_qualification = extract_qualification(job_description)

    qualification_match = int(
        qualification_matches(
            candidate_qualification,
            required_qualification
        )
    )

    vectorizer = TfidfVectorizer(stop_words="english")
    vectorizer.fit([resume, job_description])

    resume_vector = vectorizer.transform([resume])
    job_vector = vectorizer.transform([job_description])

    text_similarity = cosine_similarity(
        resume_vector, job_vector
    )[0][0]

    feature_values = [
        skill_match,
        experience_match,
        qualification_match,
        text_similarity
    ]

    features = pd.DataFrame(
        [feature_values],
        columns=feature_columns
    )

    prediction = model.predict(features)[0]

    rubric_score = (
        0.60 * skill_match
        + 0.25 * experience_match
        + 0.15 * qualification_match
    ) * 100

    return {
        "matching_score": round(rubric_score, 2),
        "predicted_suitability": str(prediction),
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "candidate_experience": candidate_experience,
        "required_experience": required_experience,
        "candidate_qualification": candidate_qualification,
        "required_qualification": required_qualification,
        "skill_match": round(skill_match, 2),
        "experience_match": round(experience_match, 2),
        "qualification_match": qualification_match,
        "text_similarity": round(float(text_similarity), 2)
    }


if __name__ == "__main__":
    resume = """
    JOHN DOE

    PROFESSIONAL SUMMARY
    Data Analyst with 3 years of experience.

    TECHNICAL SKILLS
    Python, SQL, Power BI, Excel

    WORK EXPERIENCE
    Worked as a Data Analyst for 3 years.

    EDUCATION
    B.E. in Computer Science

    PROJECTS
    Sales Prediction using Machine Learning.

    CERTIFICATIONS
    Python Programming Certificate.
    """

    job_description = """
    We are hiring a Data Analyst with 2 years of experience.
    Required skills include Python, SQL, Power BI,
    Tableau and Data Visualization.
    Bachelor's degree in Computer Science required.
    """

    sections = extract_resume_sections(resume)

    for section, content in sections.items():
        print(section, ":", content)

    result = predict(resume, job_description)

    for key, value in result.items():
        print(f"{key}: {value}")

