import os
import ast
import pandas as pd
import sys
sys.stdout.reconfigure(encoding="utf-8")

os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Load features
# -----------------------------
resume_df = pd.read_csv("data/resume_features.csv")
jd_df = pd.read_csv("data/jd_features.csv")

def to_skill_set(value):
    try:
        skills = ast.literal_eval(value) if isinstance(value, str) else []
        return set(skill.lower() for skill in skills)
    except Exception:
        return set()

rows = []

for i in range(len(resume_df)):
    resume_skills = to_skill_set(resume_df.loc[i, "skills"])

    for j in range(len(jd_df)):
        jd_skills = to_skill_set(jd_df.loc[j, "skills"])

        matched_skills = sorted(list(resume_skills & jd_skills))
        missing_skills = sorted(list(jd_skills - resume_skills))
        extra_skills = sorted(list(resume_skills - jd_skills))

        rows.append({
            "resume_index": i,
            "jd_index": j,
            "matched_skills": ", ".join(matched_skills),
            "missing_skills": ", ".join(missing_skills),
            "extra_skills": ", ".join(extra_skills),
            "matched_skill_count": len(matched_skills),
            "missing_skill_count": len(missing_skills),
            "extra_skill_count": len(extra_skills)
        })

result_df = pd.DataFrame(rows)
result_df.to_csv("outputs/skill_gap_analysis.csv", index=False)

print("✅ Batch skill gap analysis completed")
print(result_df.head())