import os
import pandas as pd
import re

os.makedirs("data", exist_ok=True)

# -----------------------------
# Load preprocessed data
# -----------------------------
resume_df = pd.read_csv("data/resume_preprocessed.csv")
skill_df = pd.read_csv("data/skill_dictionary.csv")

skills_list = skill_df["skill"].astype(str).str.lower().tolist()

# -----------------------------
# Skill Extraction
# -----------------------------
def extract_skills(text):
    text = str(text).lower()
    found = []
    for skill in skills_list:
        if skill in text:
            found.append(skill)
    return sorted(list(set(found)))

# -----------------------------
# Experience Extraction
# -----------------------------
def extract_experience(text):
    text = str(text).lower()
    match = re.search(r'(\d+(?:\.\d+)?)\s*(?:\+?\s*)?(year|years|yr|yrs)', text)
    if match:
        return float(match.group(1))
    if "fresher" in text:
        return 0.0
    return 0.0

# -----------------------------
# Education Extraction
# -----------------------------
def extract_education(text):
    text = str(text).lower()

    pg_keywords = ["mtech", "m.e", "msc", "mba", "master", "mca", "pg"]
    ug_keywords = ["btech", "b.e", "be", "bsc", "bca", "bcom", "ba", "bachelor", "ug"]

    if any(word in text for word in pg_keywords):
        return "PG"
    elif any(word in text for word in ug_keywords):
        return "UG"
    else:
        return "Other"

# -----------------------------
# Apply Feature Engineering
# -----------------------------
resume_df["skills"] = resume_df["clean_text"].apply(extract_skills)
resume_df["num_skills"] = resume_df["skills"].apply(len)
resume_df["experience_years"] = resume_df["clean_text"].apply(extract_experience)
resume_df["education_level"] = resume_df["clean_text"].apply(extract_education)
resume_df["resume_length"] = resume_df["clean_text"].apply(lambda x: len(str(x).split()))

# -----------------------------
# Save output
# -----------------------------
resume_df.to_csv("data/resume_features.csv", index=False)

print(" Resume feature engineering completed")