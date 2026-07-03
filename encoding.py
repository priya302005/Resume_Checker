import os
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Load cleaned resume features
# -----------------------------
df = pd.read_csv("data/resume_without_outliers.csv")

# Fill nulls safely
df["clean_text"] = df["clean_text"].fillna("")
df["education_level"] = df["education_level"].fillna("Other")
df[["experience_years", "num_skills", "resume_length"]] = df[
    ["experience_years", "num_skills", "resume_length"]
].fillna(0)

# -----------------------------
# TEXT ENCODING: TF-IDF
# -----------------------------
tfidf = TfidfVectorizer(max_features=500)
tfidf_matrix = tfidf.fit_transform(df["clean_text"])

tfidf_df = pd.DataFrame(
    tfidf_matrix.toarray(),
    columns=tfidf.get_feature_names_out()
)

# -----------------------------
# CATEGORICAL ENCODING: One-Hot
# -----------------------------
ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
edu_encoded = ohe.fit_transform(df[["education_level"]])

edu_df = pd.DataFrame(
    edu_encoded,
    columns=ohe.get_feature_names_out(["education_level"])
)

# -----------------------------
# NUMERICAL SCALING
# -----------------------------
scaler = StandardScaler()
num_scaled = scaler.fit_transform(
    df[["experience_years", "num_skills", "resume_length"]]
)

num_df = pd.DataFrame(
    num_scaled,
    columns=["experience_scaled", "skills_scaled", "length_scaled"]
)

# -----------------------------
# FINAL FEATURE MATRIX
# -----------------------------
final_df = pd.concat([tfidf_df, edu_df, num_df], axis=1)

# -----------------------------
# Save
# -----------------------------
final_df.to_csv("data/final_encoded_features.csv", index=False)

feature_names_df = pd.DataFrame({"feature_name": final_df.columns})
feature_names_df.to_csv("outputs/final_feature_names.csv", index=False)

print(" Encoding completed")
print("Encoded feature shape:", final_df.shape)