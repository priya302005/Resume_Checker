import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8")
scripts = [
    "preprocess.py",
    "feature_engineering.py",
    "jd_feature_engineering.py",
    "outlier_detection.py",
    "encoding.py",
    "feature_selection.py",
    "matching.py",
    "skill_gap_analysis.py",
    "resume_scoring.py",
    "recommendation.py",
    "visualization.py"
]

print("🚀 Starting full resume screening pipeline...\n")

for script in scripts:
    print(f"▶ Running {script} ...")
    result = subprocess.run([sys.executable, script])

    if result.returncode != 0:
        print(f"❌ Error occurred while running {script}")
        break
    else:
        print(f"✅ {script} completed\n")

print("🏁 Pipeline execution finished")