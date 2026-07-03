import os
import pandas as pd
import re
import nltk
import sys
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
os.makedirs("data", exist_ok=True)
nltk.download("punkt")
nltk.download("stopwords")
nltk.download("wordnet")
resume_df = pd.read_csv("data/resume_dataset.csv")
jd_df = pd.read_csv("data/job_description_dataset.csv")
stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()
def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = word_tokenize(text)
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(tokens)
resume_df["clean_text"] = resume_df["resume_text"].apply(preprocess_text)
jd_df["clean_text"] = jd_df["job_description"].apply(preprocess_text)
resume_df.to_csv("data/resume_preprocessed.csv", index=False)
jd_df.to_csv("data/job_description_preprocessed.csv", index=False)
print("✅ Preprocessing completed")