
import streamlit as st
import fitz
from src.prediction import predict

st.set_page_config(
    page_title="AI Resume Matcher",
    page_icon="📄",
    layout="wide"
)

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.block-container {
    padding-top: 2rem;
}
h1 {
    color: #17365d;
}
h2, h3 {
    color: #24476b;
}
.stButton button {
    width: 100%;
    background-color: #2457a7;
    color: white;
    border-radius: 8px;
    height: 45px;
}
</style>
""", unsafe_allow_html=True)

st.title("AI Resume Matching System")
st.caption("Intelligent candidate-job suitability analysis")

st.sidebar.title("About the System")
st.sidebar.write(
    "This application evaluates resumes against job descriptions "
    "using machine learning and text analysis."
)

st.sidebar.info(
    "Upload a PDF resume or paste resume text, enter a job description, "
    "and analyze the candidate."
)

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Resume Details")

    uploaded_file = st.file_uploader(
        "Upload Resume (PDF)",
        type=["pdf"]
    )

    resume_text = st.text_area(
        "Or paste resume text",
        height=280
    )

with right:
    st.subheader("Job Description")

    job_description = st.text_area(
        "Paste job description",
        height=350
    )

st.divider()

if st.button("Analyze Resume"):

    if uploaded_file is not None:
        try:
            document = fitz.open(
                stream=uploaded_file.getvalue(),
                filetype="pdf"
            )
            resume_text = "\n".join(
                page.get_text() for page in document
            )
            document.close()
            if not resume_text.strip():
                st.error("No readable text found in this PDF. It may be scanned or image-based. Please upload a text-based PDF or paste the resume text.")
                st.stop()
        except Exception:
            st.error("Unable to read the PDF.")
            st.stop()

    if not resume_text.strip():
        st.error("Please provide resume text.")
    elif not job_description.strip():
        st.error("Please provide a job description.")
    else:
        result = predict(resume_text, job_description)

        st.header("Candidate Analysis Results")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "Matching Score",
                f"{result['matching_score']}/100"
            )

        with col2:
            suitability = result["predicted_suitability"]

            if suitability == "Suitable":
                st.success(f"Prediction: {suitability}")
            elif suitability == "Partially Suitable":
                st.warning(f"Prediction: {suitability}")
            else:
                st.error(f"Prediction: {suitability}")

        st.progress(
            min(max(result["matching_score"] / 100, 0), 1)
        )

        st.divider()

        st.subheader("Skills Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Matched Skills**")
            if result["matched_skills"]:
                for skill in result["matched_skills"]:
                    st.success(skill)
            else:
                st.write("No matching skills found.")

        with col2:
            st.markdown("**Missing Required Skills**")
            if result["missing_skills"]:
                for skill in result["missing_skills"]:
                    st.warning(skill)
            else:
                st.success("No missing skills detected.")

        st.divider()

        st.subheader("Experience Analysis")

        col1, col2 = st.columns(2)

        col1.metric(
            "Candidate Experience",
            f"{result['candidate_experience']} years"
        )

        col2.metric(
            "Required Experience",
            f"{result['required_experience']} years"
        )

        st.write(
            f"Experience Match: {result['experience_match'] * 100:.0f}%"
        )

        st.divider()

        st.subheader("Qualification Analysis")

        col1, col2 = st.columns(2)

        col1.write(
            f"**Candidate:** {result['candidate_qualification']}"
        )

        col2.write(
            f"**Required:** {result['required_qualification']}"
        )

        if result["qualification_match"] == 1:
            st.success("Qualification matched")
        else:
            st.warning("Qualification did not match or was not identified")

        st.divider()

        st.subheader("Additional Metrics")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Skill Match",
            f"{result['skill_match'] * 100:.0f}%"
        )

        col2.metric(
            "Text Similarity",
            f"{result['text_similarity']:.2f}"
        )

        col3.metric(
            "Qualification Match",
            str(result["qualification_match"])
        )
