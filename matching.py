import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import sys
sys.stdout.reconfigure(encoding="utf-8")

os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Load data
# -----------------------------
resume_df = pd.read_csv("data/resume_preprocessed.csv")
jd_df = pd.read_csv("data/job_description_preprocessed.csv")

resume_df["clean_text"] = resume_df["clean_text"].fillna("")
jd_df["clean_text"] = jd_df["clean_text"].fillna("")

# -----------------------------
# Combine text and vectorize
# -----------------------------
all_text = pd.concat([resume_df["clean_text"], jd_df["clean_text"]], axis=0).tolist()

vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(all_text)

resume_matrix = tfidf_matrix[:len(resume_df)]
jd_matrix = tfidf_matrix[len(resume_df):]

similarity_matrix = cosine_similarity(resume_matrix, jd_matrix)

# -----------------------------
# Save full similarity matrix
# -----------------------------
similarity_df = pd.DataFrame(similarity_matrix)
similarity_df.to_csv("outputs/resume_jd_similarity_matrix.csv", index=False)

# -----------------------------
# Build ranking output
# -----------------------------
ranking_rows = []

for i in range(similarity_matrix.shape[0]):
    for j in range(similarity_matrix.shape[1]):
        score = round(similarity_matrix[i][j] * 100, 2)
        ranking_rows.append({
            "resume_index": i,
            "jd_index": j,
            "match_percentage": score
        })

ranking_df = pd.DataFrame(ranking_rows)
ranking_df = ranking_df.sort_values(by="match_percentage", ascending=False)
ranking_df.to_csv("outputs/resume_jd_match_rankings.csv", index=False)

# -----------------------------
# Top match per resume
# -----------------------------
top_match_per_resume = ranking_df.groupby("resume_index").head(1)
top_match_per_resume.to_csv("outputs/top_match_per_resume.csv", index=False)

print("✅ Batch matching and ranking completed")
print("Top 10 overall matches:")
print(ranking_df.head(10))