import os
import ast
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import sys
sys.stdout.reconfigure(encoding="utf-8")

os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Load datasets
# -----------------------------
resume_raw = pd.read_csv("data/resume_dataset.csv")
resume_features = pd.read_csv("data/resume_features.csv")
score_df = pd.read_csv("outputs/resume_scores.csv")

# -----------------------------
# Convert skills column from string to list
# -----------------------------
def safe_eval(x):
    try:
        return ast.literal_eval(x) if isinstance(x, str) else []
    except Exception:
        return []

resume_features["skills"] = resume_features["skills"].apply(safe_eval)

# -----------------------------
# 1. Top Skills Visualization
# -----------------------------
all_skills = []
for skill_list in resume_features["skills"]:
    all_skills.extend(skill_list)

skill_counts = Counter(all_skills)
top_skills = skill_counts.most_common(10)

skills = [item[0] for item in top_skills]
counts = [item[1] for item in top_skills]

plt.figure(figsize=(10, 6))
plt.bar(skills, counts)
plt.xticks(rotation=45, ha="right")
plt.title("Top 10 Extracted Skills")
plt.xlabel("Skills")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/top_skills.png")
plt.close()

# -----------------------------
# 2. Education Level Distribution
# -----------------------------
edu_counts = resume_features["education_level"].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(edu_counts.index, edu_counts.values)
plt.title("Education Level Distribution")
plt.xlabel("Education Level")
plt.ylabel("Number of Resumes")
plt.tight_layout()
plt.savefig("outputs/education_distribution.png")
plt.close()

# -----------------------------
# 3. Experience Distribution
# -----------------------------
plt.figure(figsize=(8, 5))
plt.hist(resume_features["experience_years"], bins=10, edgecolor="black")
plt.title("Experience Distribution")
plt.xlabel("Years of Experience")
plt.ylabel("Number of Resumes")
plt.tight_layout()
plt.savefig("outputs/experience_distribution.png")
plt.close()

# -----------------------------
# 4. Resume Length Distribution
# -----------------------------
plt.figure(figsize=(8, 5))
plt.hist(resume_features["resume_length"], bins=15, edgecolor="black")
plt.title("Resume Length Distribution")
plt.xlabel("Resume Length (Word Count)")
plt.ylabel("Number of Resumes")
plt.tight_layout()
plt.savefig("outputs/resume_length_distribution.png")
plt.close()

# -----------------------------
# 5. Number of Skills Distribution
# -----------------------------
plt.figure(figsize=(8, 5))
plt.hist(resume_features["num_skills"], bins=10, edgecolor="black")
plt.title("Number of Skills Distribution")
plt.xlabel("Number of Skills")
plt.ylabel("Number of Resumes")
plt.tight_layout()
plt.savefig("outputs/num_skills_distribution.png")
plt.close()

# -----------------------------
# 6. Before vs After Feature Engineering
# -----------------------------
raw_avg_length = resume_raw["resume_text"].astype(str).apply(lambda x: len(x.split())).mean()
feature_avg_length = resume_features["resume_length"].mean()
avg_num_skills = resume_features["num_skills"].mean()
avg_experience = resume_features["experience_years"].mean()

labels = [
    "Avg Raw Resume Length",
    "Avg Processed Resume Length",
    "Avg Number of Skills",
    "Avg Experience"
]
values = [
    raw_avg_length,
    feature_avg_length,
    avg_num_skills,
    avg_experience
]

plt.figure(figsize=(10, 6))
plt.bar(labels, values)
plt.xticks(rotation=20, ha="right")
plt.title("Before vs After Feature Engineering Summary")
plt.ylabel("Average Value")
plt.tight_layout()
plt.savefig("outputs/before_after_feature_engineering.png")
plt.close()

# -----------------------------
# 7. Match Label Distribution
# -----------------------------
label_counts = score_df["match_label"].value_counts()

plt.figure(figsize=(8, 5))
plt.bar(label_counts.index, label_counts.values)
plt.title("Match Label Distribution")
plt.xlabel("Match Label")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("outputs/match_label_distribution.png")
plt.close()

print("✅ Visualization images saved in outputs/")