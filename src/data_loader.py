import pandas as pd
from src.config import RAW_DIR


def load_resumes(filename="Resume.csv"):
    """Load a resume dataset and standardise columns to Category, Resume."""
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Put the file in {RAW_DIR}")
    df = pd.read_csv(path)
    df = df.rename(columns={"Resume_str": "Resume", "resume_str": "Resume",
                            "category": "Category", "resume": "Resume"})
    return df[["Category", "Resume"]]