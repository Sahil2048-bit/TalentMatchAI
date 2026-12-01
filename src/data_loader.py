import pandas as pd
from src.config import RAW_DIR


def load_resumes(filename="UpdatedResumeDataSet.csv"):
    """Load the resume dataset (columns: Category, Resume)."""
    path = RAW_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Put the file in {RAW_DIR}")
    return pd.read_csv(path)