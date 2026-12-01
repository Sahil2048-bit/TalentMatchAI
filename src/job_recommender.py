import pandas as pd
from src.config import PROCESSED_DIR
from src.classifier import load_model
from src.embeddings import embed_texts, load_embeddings
from src.matching_engine import top_matches
from src.skill_extractor import skill_gap
from src.preprocessing import preprocess_text

_cache = {}


def _resources():
    """Load jobs, job embeddings and the classifier once."""
    if not _cache:
        _cache["jobs"] = pd.read_csv(PROCESSED_DIR / "jobs_sample.csv")
        _cache["job_vecs"] = load_embeddings("job_embeddings")
        _cache["vectorizer"], _cache["classifier"] = load_model()
    return _cache


def predict_category(resume_text):
    r = _resources()
    X = r["vectorizer"].transform([preprocess_text(resume_text)])
    return r["classifier"].predict(X)[0]


def recommend_jobs(resume_text, k=5):
    """Return the top k jobs with scores and skill gaps."""
    r = _resources()
    resume_vec = embed_texts([resume_text[:2000]])[0]
    idx, scores = top_matches(resume_vec, r["job_vecs"], k=k)
    results = []
    for i, s in zip(idx, scores):
        row = r["jobs"].iloc[i]
        gap = skill_gap(resume_text, row["description"])
        results.append({
            "title": row["title"],
            "company": row["company_name"],
            "location": row["location"],
            "url": row["job_posting_url"],
            "description": row["description"],
            "score": round(float(s), 3),
            "skill_match_pct": gap["match_pct"],
            "matched": gap["matched"],
            "missing": gap["missing"],
        })
    return results


def predict_top_categories(resume_text, n=3):
    """Return the n most likely categories (scores are not percentages)."""
    r = _resources()
    X = r["vectorizer"].transform([preprocess_text(resume_text)])
    scores = r["classifier"].decision_function(X)[0]
    classes = r["classifier"].classes_
    order = scores.argsort()[::-1][:n]
    return [(classes[i], float(scores[i])) for i in order]