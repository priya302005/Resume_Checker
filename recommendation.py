import os
import pandas as pd
import sys
sys.stdout.reconfigure(encoding="utf-8")

os.makedirs("outputs", exist_ok=True)

score_df = pd.read_csv("outputs/resume_scores.csv")
skill_gap_df = pd.read_csv("outputs/skill_gap_analysis.csv")

merged_df = pd.merge(score_df, skill_gap_df, on=["resume_index", "jd_index"], how="left")

recommendation_rows = []

for _, row in merged_df.iterrows():
    recommendations = []

    text_score = row["text_score"]
    final_score = row["final_score"]
    missing_skills = str(row["missing_skills"]).strip()

    if text_score < 50:
        recommendations.append("Improve job-specific keywords in the resume.")
    elif text_score < 75:
        recommendations.append("Add more domain-relevant projects and keywords.")
    else:
        recommendations.append("Resume content is strongly aligned with the job description.")

    if missing_skills and missing_skills != "nan":
        recommendations.append(f"Try to add or learn these missing skills: {missing_skills}")

    if final_score >= 80:
        recommendations.append("Candidate is a strong fit for this job role.")
    elif final_score >= 60:
        recommendations.append("Candidate is a moderate fit and can improve with skill alignment.")
    else:
        recommendations.append("Candidate needs significant improvement for this role.")

    recommendations.append("Add measurable achievements and tailor summary/objective for the role.")

    recommendation_rows.append({
        "resume_index": row["resume_index"],
        "jd_index": row["jd_index"],
        "final_score": row["final_score"],
        "match_label": row["match_label"],
        "recommendations": " | ".join(recommendations)
    })

recommendation_df = pd.DataFrame(recommendation_rows)
recommendation_df.to_csv("outputs/recommendations.csv", index=False)

print("✅ Batch recommendation generation completed")
print(recommendation_df.head())