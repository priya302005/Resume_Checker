import os
import ast
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sys
sys.stdout.reconfigure(encoding="utf-8")

os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Load files
# -----------------------------
resume_preprocessed = pd.read_csv("data/resume_preprocessed.csv")
jd_preprocessed = pd.read_csv("data/job_description_preprocessed.csv")
resume_features = pd.read_csv("data/resume_features.csv")
jd_features = pd.read_csv("data/jd_features.csv")

def safe_set(value):
    try:
        return set(ast.literal_eval(value)) if isinstance(value, str) else set()
    except Exception:
        return set()

rows = []

for i in range(len(resume_preprocessed)):
    resume_text = str(resume_preprocessed.loc[i, "clean_text"])

    for j in range(len(jd_preprocessed)):
        jd_text = str(jd_preprocessed.loc[j, "clean_text"])

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
        text_similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
        text_score = round(text_similarity * 100, 2)

        resume_skills = safe_set(resume_features.loc[i, "skills"])
        jd_skills = safe_set(jd_features.loc[j, "skills"])

        if len(jd_skills) > 0:
            skill_score = round((len(resume_skills & jd_skills) / len(jd_skills)) * 100, 2)
        else:
            skill_score = 0.0

        resume_exp = float(resume_features.loc[i, "experience_years"])
        jd_exp = float(jd_features.loc[j, "experience_required"])

        if jd_exp == 0:
            experience_score = 100.0
        elif resume_exp >= jd_exp:
            experience_score = 100.0
        else:
            experience_score = round((resume_exp / jd_exp) * 100, 2)

        resume_edu = str(resume_features.loc[i, "education_level"]).strip().lower()
        jd_edu = str(jd_features.loc[j, "education_required"]).strip().lower()

        if jd_edu == "other":
            education_score = 100.0
        elif resume_edu == jd_edu:
            education_score = 100.0
        else:
            education_score = 0.0

        final_score = round(
            (0.4 * text_score) +
            (0.3 * skill_score) +
            (0.2 * experience_score) +
            (0.1 * education_score),
            2
        )

        if final_score >= 80:
            match_label = "Highly Matched"
        elif final_score >= 60:
            match_label = "Moderately Matched"
        else:
            match_label = "Low Matched"

        rows.append({
            "resume_index": i,
            "jd_index": j,
            "text_score": text_score,
            "skill_score": skill_score,
            "experience_score": experience_score,
            "education_score": education_score,
            "final_score": final_score,
            "match_label": match_label
        })

score_df = pd.DataFrame(rows)
score_df = score_df.sort_values(by="final_score", ascending=False)

score_df.to_csv("outputs/resume_scores.csv", index=False)
score_df.groupby("resume_index").head(1).to_csv("outputs/top_scored_match_per_resume.csv", index=False)

print("✅ Batch resume scoring completed")
print(score_df.head(10))