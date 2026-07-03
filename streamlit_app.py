import ast
import subprocess
import sys
import os
from pathlib import Path

import pandas as pd
import streamlit as st

# -------------------------------------------------
# UTF-8 FIX FOR WINDOWS EMOJI ERROR
# -------------------------------------------------
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

os.environ["PYTHONIOENCODING"] = "utf-8"

# -------------------------------------------------
# BASE PATHS
# -------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

# -------------------------------------------------
# PIPELINE PHASES
# -------------------------------------------------
PHASES = [
    ("Preprocessing", "preprocess.py"),
    ("Resume Feature Engineering", "feature_engineering.py"),
    ("JD Feature Engineering", "jd_feature_engineering.py"),
    ("Outlier Detection", "outlier_detection.py"),
    ("Encoding", "encoding.py"),
    ("Feature Selection + PCA", "feature_selection.py"),
    ("Matching", "matching.py"),
    ("Skill Gap Analysis", "skill_gap_analysis.py"),
    ("Resume Scoring", "resume_scoring.py"),
    ("Recommendation", "recommendation.py"),
    ("Visualization", "visualization.py"),
]

# -------------------------------------------------
# SAFE CSV READER
# -------------------------------------------------
def safe_read_csv(path: Path):
    try:
        if path.exists():
            return pd.read_csv(path)
        return None
    except Exception as e:
        st.error(f"Error reading {path.name}: {e}")
        return None

# -------------------------------------------------
# RUN SCRIPT SAFELY
# -------------------------------------------------
def run_script(script_name: str):
    script_path = BASE_DIR / script_name

    if not script_path.exists():
        return False, f"File not found: {script_name}"

    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}
        )

        output = (result.stdout or "").strip()
        error = (result.stderr or "").strip()

        if result.returncode == 0:
            return True, output if output else "Completed successfully"

        return False, output + "\n" + error

    except Exception as e:
        return False, str(e)

# -------------------------------------------------
# RUN FULL PIPELINE
# -------------------------------------------------
def run_full_pipeline():
    logs = []

    for phase_name, script_name in PHASES:
        ok, msg = run_script(script_name)
        logs.append((phase_name, ok, msg))

        if not ok:
            break

    return logs

# -------------------------------------------------
# PARSE SKILL LIST
# -------------------------------------------------
def parse_skill_column(series: pd.Series):
    def parse_value(value):
        try:
            if isinstance(value, str):
                parsed = ast.literal_eval(value)
                if isinstance(parsed, list):
                    return ", ".join(parsed)
            return str(value)
        except Exception:
            return str(value)

    return series.apply(parse_value)

# -------------------------------------------------
# TITLE
# -------------------------------------------------
st.title("📄 AI Resume Analyzer Dashboard")
st.write("Interactive dashboard to run and display each phase of the resume screening pipeline.")

# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------
with st.sidebar:
    st.header("Pipeline Control")

    selected_phase = st.radio(
        "Choose Phase",
        [name for name, _ in PHASES] + ["Run Full Pipeline", "Project Summary"]
    )

    st.markdown("---")
    st.write("Current Folder:")
    st.code(str(BASE_DIR))

# -------------------------------------------------
# PROJECT SUMMARY
# -------------------------------------------------
if selected_phase == "Project Summary":
    st.subheader("Project Summary")

    summary_df = pd.DataFrame(
        [
            ["Preprocessing", "Completed", "Lowercasing, punctuation removal, tokenization, stopword removal, lemmatization"],
            ["Resume Feature Engineering", "Completed", "Skill extraction, experience extraction, education extraction, resume length"],
            ["JD Feature Engineering", "Completed", "JD skill extraction, required experience, education requirement, JD length"],
            ["Outlier Detection", "Completed", "Z-score, IQR and Isolation Forest based outlier detection"],
            ["Encoding", "Completed", "TF-IDF, One-Hot Encoding and StandardScaler"],
            ["Feature Selection + PCA", "Completed", "Variance Threshold and PCA dimensionality reduction"],
            ["Matching", "Completed", "Cosine similarity between resume and job description"],
            ["Skill Gap Analysis", "Completed", "Matched skills, missing skills and extra skills"],
            ["Resume Scoring", "Completed", "Final weighted score generation"],
            ["Recommendation", "Completed", "Resume improvement suggestions"],
            ["Visualization", "Completed", "Charts for skills, scores, education, experience and labels"],
        ],
        columns=["Module", "Status", "Work Done"]
    )

    st.dataframe(summary_df, use_container_width=True)

# -------------------------------------------------
# RUN FULL PIPELINE
# -------------------------------------------------
elif selected_phase == "Run Full Pipeline":
    st.subheader("Run Entire Pipeline")

    if st.button("🚀 Run Full Pipeline"):
        logs = run_full_pipeline()

        for phase_name, ok, msg in logs:
            if ok:
                st.success(f"✅ {phase_name} completed")
                st.code(msg)
            else:
                st.error(f"❌ {phase_name} failed")
                st.code(msg)
                break

# -------------------------------------------------
# INDIVIDUAL PHASE
# -------------------------------------------------
else:
    phase_to_script = dict(PHASES)
    script_name = phase_to_script[selected_phase]

    col1, col2 = st.columns([1, 3])

    with col1:
        if st.button(f"▶ Run {selected_phase}"):
            ok, msg = run_script(script_name)

            if ok:
                st.success(f"✅ {selected_phase} completed")
            else:
                st.error(f"❌ {selected_phase} failed")

            st.code(msg)

    with col2:
        st.info(f"Script used: {script_name}")

    # ---------------------------------------------
    # PREPROCESSING
    # ---------------------------------------------
    if selected_phase == "Preprocessing":
        resume_raw = safe_read_csv(DATA_DIR / "resume_dataset.csv")
        resume_clean = safe_read_csv(DATA_DIR / "resume_preprocessed.csv")

        jd_raw = safe_read_csv(DATA_DIR / "job_description_dataset.csv")
        jd_clean = safe_read_csv(DATA_DIR / "job_description_preprocessed.csv")

        if resume_raw is not None:
            st.subheader("Raw Resume Data")
            st.dataframe(resume_raw.head(), use_container_width=True)

        if resume_clean is not None:
            st.subheader("Preprocessed Resume Data")
            st.dataframe(resume_clean.head(), use_container_width=True)

        if resume_raw is not None and resume_clean is not None:
            if "resume_text" in resume_raw.columns and "clean_text" in resume_clean.columns:
                st.subheader("Before vs After Resume Preprocessing")

                compare_df = pd.DataFrame({
                    "Original Resume Text": resume_raw["resume_text"].astype(str).head(5).reset_index(drop=True),
                    "Cleaned Resume Text": resume_clean["clean_text"].astype(str).head(5).reset_index(drop=True),
                })

                st.dataframe(compare_df, use_container_width=True)

        if jd_raw is not None and jd_clean is not None:
            if "job_description" in jd_raw.columns and "clean_text" in jd_clean.columns:
                st.subheader("Before vs After JD Preprocessing")

                jd_compare = pd.DataFrame({
                    "Original Job Description": jd_raw["job_description"].astype(str).head(5).reset_index(drop=True),
                    "Cleaned Job Description": jd_clean["clean_text"].astype(str).head(5).reset_index(drop=True),
                })

                st.dataframe(jd_compare, use_container_width=True)

    # ---------------------------------------------
    # RESUME FEATURE ENGINEERING
    # ---------------------------------------------
    elif selected_phase == "Resume Feature Engineering":
        df = safe_read_csv(DATA_DIR / "resume_features.csv")

        if df is not None:
            show_df = df.copy()

            if "skills" in show_df.columns:
                show_df["skills"] = parse_skill_column(show_df["skills"])

            st.subheader("Resume Feature Engineering Output")
            st.dataframe(show_df.head(10), use_container_width=True)

            if len(show_df) > 0:
                c1, c2, c3, c4 = st.columns(4)

                if "num_skills" in show_df.columns:
                    c1.metric("Average Skills", round(show_df["num_skills"].mean(), 2))

                if "experience_years" in show_df.columns:
                    c2.metric("Average Experience", round(show_df["experience_years"].mean(), 2))

                if "resume_length" in show_df.columns:
                    c3.metric("Average Resume Length", round(show_df["resume_length"].mean(), 2))

                c4.metric("Total Resumes", len(show_df))

    # ---------------------------------------------
    # JD FEATURE ENGINEERING
    # ---------------------------------------------
    elif selected_phase == "JD Feature Engineering":
        df = safe_read_csv(DATA_DIR / "jd_features.csv")

        if df is not None:
            show_df = df.copy()

            if "skills" in show_df.columns:
                show_df["skills"] = parse_skill_column(show_df["skills"])

            st.subheader("JD Feature Engineering Output")
            st.dataframe(show_df.head(10), use_container_width=True)

            if len(show_df) > 0:
                c1, c2, c3, c4 = st.columns(4)

                if "num_skills" in show_df.columns:
                    c1.metric("Average Skills Required", round(show_df["num_skills"].mean(), 2))

                if "experience_required" in show_df.columns:
                    c2.metric("Average Experience Required", round(show_df["experience_required"].mean(), 2))

                if "jd_length" in show_df.columns:
                    c3.metric("Average JD Length", round(show_df["jd_length"].mean(), 2))

                c4.metric("Total Job Descriptions", len(show_df))

    # ---------------------------------------------
    # OUTLIER DETECTION
    # ---------------------------------------------
    elif selected_phase == "Outlier Detection":
        summary = safe_read_csv(OUTPUT_DIR / "outlier_summary.csv")
        checked = safe_read_csv(DATA_DIR / "resume_outlier_checked.csv")
        clean_df = safe_read_csv(DATA_DIR / "resume_without_outliers.csv")

        if summary is not None:
            st.subheader("Outlier Summary")
            st.dataframe(summary, use_container_width=True)

        if checked is not None:
            st.subheader("Outlier Checked Data")
            st.dataframe(checked.head(10), use_container_width=True)

        if clean_df is not None:
            st.subheader("Data After Removing Outliers")
            st.dataframe(clean_df.head(10), use_container_width=True)

    # ---------------------------------------------
    # ENCODING
    # ---------------------------------------------
    elif selected_phase == "Encoding":
        df = safe_read_csv(DATA_DIR / "final_encoded_features.csv")
        feature_names = safe_read_csv(OUTPUT_DIR / "final_feature_names.csv")

        if df is not None:
            st.subheader("Encoded Feature Matrix")
            st.write("Shape:", df.shape)
            st.dataframe(df.head(10), use_container_width=True)

        if feature_names is not None:
            st.subheader("Final Feature Names")
            st.dataframe(feature_names.head(50), use_container_width=True)

    # ---------------------------------------------
    # FEATURE SELECTION + PCA
    # ---------------------------------------------
    elif selected_phase == "Feature Selection + PCA":
        selected_df = safe_read_csv(DATA_DIR / "selected_features.csv")
        pca_df = safe_read_csv(DATA_DIR / "pca_features.csv")
        explained_df = safe_read_csv(OUTPUT_DIR / "pca_explained_variance.csv")

        if selected_df is not None:
            st.subheader("Selected Features")
            st.write("Shape:", selected_df.shape)
            st.dataframe(selected_df.head(10), use_container_width=True)

        if pca_df is not None:
            st.subheader("PCA Features")
            st.write("Shape:", pca_df.shape)
            st.dataframe(pca_df.head(10), use_container_width=True)

        if explained_df is not None:
            st.subheader("PCA Explained Variance")
            st.dataframe(explained_df, use_container_width=True)

    # ---------------------------------------------
    # MATCHING
    # ---------------------------------------------
    elif selected_phase == "Matching":
        rankings = safe_read_csv(OUTPUT_DIR / "resume_jd_match_rankings.csv")
        top_matches = safe_read_csv(OUTPUT_DIR / "top_match_per_resume.csv")
        matrix = safe_read_csv(OUTPUT_DIR / "resume_jd_similarity_matrix.csv")

        if rankings is not None:
            st.subheader("All Resume-JD Match Rankings")
            st.dataframe(rankings.head(20), use_container_width=True)

        if top_matches is not None:
            st.subheader("Top Match Per Resume")
            st.dataframe(top_matches, use_container_width=True)

        if matrix is not None:
            st.subheader("Similarity Matrix")
            st.dataframe(matrix.head(10), use_container_width=True)

    # ---------------------------------------------
    # SKILL GAP ANALYSIS
    # ---------------------------------------------
    elif selected_phase == "Skill Gap Analysis":
        df = safe_read_csv(OUTPUT_DIR / "skill_gap_analysis.csv")

        if df is not None:
            st.subheader("Skill Gap Analysis Output")
            st.dataframe(df.head(20), use_container_width=True)

    # ---------------------------------------------
    # RESUME SCORING
    # ---------------------------------------------
    elif selected_phase == "Resume Scoring":
        score_df = safe_read_csv(OUTPUT_DIR / "resume_scores.csv")
        top_score_df = safe_read_csv(OUTPUT_DIR / "top_scored_match_per_resume.csv")

        if score_df is not None:
            st.subheader("All Resume Scores")
            st.dataframe(score_df.head(20), use_container_width=True)

        if top_score_df is not None:
            st.subheader("Best Score Per Resume")
            st.dataframe(top_score_df, use_container_width=True)

    # ---------------------------------------------
    # RECOMMENDATION
    # ---------------------------------------------
    elif selected_phase == "Recommendation":
        df = safe_read_csv(OUTPUT_DIR / "recommendations.csv")

        if df is not None:
            st.subheader("Resume Recommendations")
            st.dataframe(df.head(20), use_container_width=True)

    # ---------------------------------------------
    # VISUALIZATION
    # ---------------------------------------------
    elif selected_phase == "Visualization":
        image_files = [
            "top_skills.png",
            "education_distribution.png",
            "experience_distribution.png",
            "resume_length_distribution.png",
            "num_skills_distribution.png",
            "before_after_feature_engineering.png",
            "match_label_distribution.png",
        ]

        st.subheader("Generated Visualizations")

        found_any = False

        for image_name in image_files:
            image_path = OUTPUT_DIR / image_name

            if image_path.exists():
                found_any = True
                st.image(
                    str(image_path),
                    caption=image_name,
                    use_container_width=True
                )

        if not found_any:
            st.warning("No visualization images found yet. Run visualization.py first.")