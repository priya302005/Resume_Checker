import os
import pandas as pd
import numpy as np
from scipy.stats import zscore
from sklearn.ensemble import IsolationForest
import sys
sys.stdout.reconfigure(encoding="utf-8")

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Load feature engineered resume data
# -----------------------------
df = pd.read_csv("data/resume_features.csv")

# -----------------------------
# Select numeric columns
# -----------------------------
num_cols = ["experience_years", "num_skills", "resume_length"]

# Fill nulls safely
df[num_cols] = df[num_cols].fillna(0)

# -----------------------------
# Z-score method
# -----------------------------
z_scores = np.abs(zscore(df[num_cols], nan_policy="omit"))
if len(df) == 1:
    df["zscore_outlier"] = False
else:
    df["zscore_outlier"] = (z_scores > 3).any(axis=1)

# -----------------------------
# IQR method
# -----------------------------
Q1 = df[num_cols].quantile(0.25)
Q3 = df[num_cols].quantile(0.75)
IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

df["iqr_outlier"] = ((df[num_cols] < lower_bound) | (df[num_cols] > upper_bound)).any(axis=1)

# -----------------------------
# Isolation Forest
# -----------------------------
if len(df) > 5:
    iso = IsolationForest(contamination=0.05, random_state=42)
    preds = iso.fit_predict(df[num_cols])
    df["isolation_outlier"] = preds == -1
else:
    df["isolation_outlier"] = False

# -----------------------------
# Final voting
# -----------------------------
df["outlier_votes"] = (
    df["zscore_outlier"].astype(int)
    + df["iqr_outlier"].astype(int)
    + df["isolation_outlier"].astype(int)
)

df["final_outlier"] = df["outlier_votes"] >= 2

# -----------------------------
# Save results
# -----------------------------
df.to_csv("data/resume_outlier_checked.csv", index=False)

clean_df = df[df["final_outlier"] == False].copy()
clean_df.to_csv("data/resume_without_outliers.csv", index=False)

summary_df = pd.DataFrame([{
    "total_rows": len(df),
    "zscore_outliers": int(df["zscore_outlier"].sum()),
    "iqr_outliers": int(df["iqr_outlier"].sum()),
    "isolation_outliers": int(df["isolation_outlier"].sum()),
    "final_outliers": int(df["final_outlier"].sum()),
    "clean_rows": len(clean_df)
}])
summary_df.to_csv("outputs/outlier_summary.csv", index=False)

print("✅ Outlier detection completed")
print(summary_df)