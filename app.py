import streamlit as st
import pdfplumber
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# SKILL DATABASE (CONTROLLED)
# -----------------------------
SKILL_DB = {
    "python", "java", "sql", "excel", "power bi", "tableau",
    "html", "css", "javascript",
    "git", "rest api",
    "data analysis", "statistics", "data cleaning",
    "machine learning", "deep learning",
    "sales", "crm", "negotiation", "marketing",
    "customer handling", "lead generation"
}

# -----------------------------
# Utility Functions
# -----------------------------
def extract_text_from_pdf(pdf_file):
    text = ""
    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            if page.extract_text():
                text += page.extract_text() + "\n"
    return text

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z ]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_skills(text):
    found_skills = set()
    for skill in SKILL_DB:
        if skill in text:
            found_skills.add(skill)
    return found_skills

def ml_similarity(resume_text, jd_text):
    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf = vectorizer.fit_transform([resume_text, jd_text])
    score = cosine_similarity(tfidf[0:1], tfidf[1:2])[0][0]
    return score * 100

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="AI Resume Analyzer", layout="centered")

st.title("🎯 AI Resume Analyzer & Job Match Assistant")
st.write(
    "Upload your resume and paste the job description. "
    "The system checks eligibility and skill match."
)

resume_file = st.file_uploader("📄 Upload Resume (PDF)", type=["pdf"])
job_description = st.text_area("📝 Paste Job Description")

if st.button("🔍 Check Eligibility"):
    if resume_file is None or job_description.strip() == "":
        st.error("Please upload a resume and paste the job description.")
        st.stop()

    with st.spinner("Analyzing..."):
        # Extract & clean text
        resume_text = clean_text(extract_text_from_pdf(resume_file))
        jd_text = clean_text(job_description)

        # ML similarity
        match_percentage = ml_similarity(resume_text, jd_text)

        # Skill extraction
        resume_skills = extract_skills(resume_text)
        jd_skills = extract_skills(jd_text)

        matched_skills = resume_skills & jd_skills
        missing_skills = jd_skills - resume_skills
        extra_skills = resume_skills - jd_skills

        # Results
        st.subheader("📊 Result")

        ELIGIBILITY_THRESHOLD = 70
        if match_percentage >= ELIGIBILITY_THRESHOLD:
            st.success("✅ You are ELIGIBLE for this job")
        else:
            st.warning("❌ You are NOT ELIGIBLE for this job")

        st.write(f"**Match Percentage:** {match_percentage:.2f}%")

        st.subheader("✅ Matching Skills")
        st.write(sorted(matched_skills) if matched_skills else "None")

        st.subheader("❌ Missing Skills")
        st.write(sorted(missing_skills) if missing_skills else "None")

        st.subheader("➕ Extra Skills in Your Resume")
        st.write(sorted(extra_skills) if extra_skills else "None")

        st.subheader("💡 Suggestions")
        if missing_skills:
            st.write("Consider learning the missing skills to improve eligibility.")
        else:
            st.write("Your skills align well with the job requirements.")

        # Download summary
        summary = f"""
Match Percentage: {match_percentage:.2f}%
Matched Skills: {', '.join(matched_skills)}
Missing Skills: {', '.join(missing_skills)}
Extra Skills: {', '.join(extra_skills)}
"""
        st.download_button(
            "📥 Download Summary",
            summary,
            file_name="resume_analysis.txt"
        )
