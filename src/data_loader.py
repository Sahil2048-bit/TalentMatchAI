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
def load_jobs_sample(filename="postings.csv", n=5000, seed=42):
    """Read the big LinkedIn file in chunks and return a random sample."""
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Put the file in {RAW_DIR}")
    cols = ["job_id", "title", "company_name", "location",
            "description", "formatted_experience_level", "job_posting_url"]
    parts = []
    for chunk in pd.read_csv(path, usecols=cols, chunksize=20000):
        chunk = chunk.dropna(subset=["title", "description"])
        parts.append(chunk.sample(frac=0.1, random_state=seed))
    df = pd.concat(parts).drop_duplicates(subset="description")
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)