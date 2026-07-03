from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import re
import pdfplumber
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app)

skill_df = pd.read_csv("data/skill_dictionary.csv")
skills_list = skill_df["skill"].str.lower().tolist()

@app.route("/")
def home():
    return "✅ AI Resume Screening Backend Running"

def extract_pdf_text(file):
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + " "
    return text

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def extract_skills(text):
    found = []
    for skill in skills_list:
        if skill in text:
            found.append(skill)
    return list(set(found))

def extract_experience(text):
    match = re.search(r"(\d+)\s*(year|years|yrs)", text)
    if match:
        return int(match.group(1))
    if "fresher" in text:
        return 0
    return 0

def extract_education(text):
    if "mtech" in text or "msc" in text or "master" in text:
        return "PG"
    elif "btech" in text or "be" in text or "bsc" in text or "bca" in text or "bachelor" in text:
        return "UG"
    return "Other"

@app.route("/analyze", methods=["POST"])
def analyze():
    resume_text = request.form.get("resume_text", "")
    jd_text = request.form.get("jd_text", "")

    if "resume_file" in request.files and request.files["resume_file"].filename != "":
        resume_text = extract_pdf_text(request.files["resume_file"])

    if "jd_file" in request.files and request.files["jd_file"].filename != "":
        jd_text = extract_pdf_text(request.files["jd_file"])

    if not resume_text or not jd_text:
        return jsonify({"error": "Resume and Job Description are required"}), 400

    clean_resume = preprocess_text(resume_text)
    clean_jd = preprocess_text(jd_text)

    resume_skills = extract_skills(clean_resume)
    jd_skills = extract_skills(clean_jd)

    matched_skills = list(set(resume_skills) & set(jd_skills))
    missing_skills = list(set(jd_skills) - set(resume_skills))
    extra_skills = list(set(resume_skills) - set(jd_skills))

    tfidf = TfidfVectorizer(max_features=500)
    vectors = tfidf.fit_transform([clean_resume, clean_jd])
    keyword_score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100

    skills_score = (len(matched_skills) / len(jd_skills) * 100) if jd_skills else 0

    resume_exp = extract_experience(clean_resume)
    jd_exp = extract_experience(clean_jd)

    if jd_exp == 0:
        experience_score = 80
    elif resume_exp >= jd_exp:
        experience_score = 100
    else:
        experience_score = (resume_exp / jd_exp) * 100

    resume_edu = extract_education(clean_resume)
    jd_edu = extract_education(clean_jd)
    education_score = 100 if resume_edu == jd_edu else 70

    final_score = (
        0.40 * skills_score +
        0.30 * keyword_score +
        0.20 * experience_score +
        0.10 * education_score
    )

    final_score = round(final_score, 2)

    if final_score >= 75:
        label = "Highly Matched"
    elif final_score >= 50:
        label = "Moderately Matched"
    else:
        label = "Low Matched"

    return jsonify({
        "overall_score": final_score,
        "match_label": label,
        "sub_scores": {
            "skills_score": round(skills_score, 2),
            "experience_score": round(experience_score, 2),
            "education_score": round(education_score, 2),
            "keyword_score": round(keyword_score, 2)
        },
        "matched_skills": matched_skills,
        "missing_skills": missing_skills,
        "extra_skills": extra_skills,
        "key_insights": [
            {"category": "Strength", "text": f"{len(matched_skills)} required skills matched with the job description."},
            {"category": "Gap", "text": f"{len(missing_skills)} required skills are missing from the resume."},
            {"category": "Opportunity", "text": "Adding missing skills and JD keywords can improve the score."}
        ],
        "recommendations": [
            {"category": "Skills", "text": "Add missing skills from the job description."},
            {"category": "Keywords", "text": "Use job-related keywords clearly in your resume."},
            {"category": "Experience", "text": "Mention projects, internships, and work experience related to the JD."},
            {"category": "Education", "text": "Highlight degree, certifications, and relevant coursework."}
        ],
        "detailed_analysis": f"The resume received {final_score}% match score. This score is calculated using skills match, TF-IDF keyword similarity, experience match, and education match."
    })

if __name__ == "__main__":
    app.run(debug=True)