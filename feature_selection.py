import os
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import PCA

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -----------------------------
# Load encoded features
# -----------------------------
df = pd.read_csv("data/final_encoded_features.csv")

# -----------------------------
# Variance Threshold
# -----------------------------
selector = VarianceThreshold(threshold=0.0)
selected_data = selector.fit_transform(df)

selected_columns = df.columns[selector.get_support()]
selected_df = pd.DataFrame(selected_data, columns=selected_columns)

# -----------------------------
# PCA
# -----------------------------
pca = PCA(n_components=0.95, random_state=42)
pca_data = pca.fit_transform(selected_df)

pca_columns = [f"PC{i+1}" for i in range(pca_data.shape[1])]
pca_df = pd.DataFrame(pca_data, columns=pca_columns)

# -----------------------------
# Save
# -----------------------------
selected_df.to_csv("data/selected_features.csv", index=False)
pca_df.to_csv("data/pca_features.csv", index=False)

explained_df = pd.DataFrame({
    "component": pca_columns,
    "explained_variance_ratio": pca.explained_variance_ratio_
})
explained_df.to_csv("outputs/pca_explained_variance.csv", index=False)

print(" Feature selection and PCA completed")
print("Original features:", df.shape[1])
print("Selected features:", selected_df.shape[1])
print("PCA components:", pca_df.shape[1])