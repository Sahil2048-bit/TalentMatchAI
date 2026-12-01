import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from src.config import PROCESSED_DIR
from src.classifier import load_model
from src.embeddings import embed_texts, load_embeddings
from src.skill_extractor import skill_gap
from src.preprocessing import preprocess_text

_cache = {}


def _resources():
    """Load jobs, embeddings, TF-IDF index and the classifier once."""
    if not _cache:
        jobs = pd.read_csv(PROCESSED_DIR / "jobs_sample.csv")
        job_text = jobs["title"] + ". " + jobs["description"].str[:1500]
        tfidf = TfidfVectorizer(stop_words="english", max_features=20000, sublinear_tf=True)
        _cache["jobs"] = jobs
        _cache["tfidf"] = tfidf
        _cache["job_tfidf"] = tfidf.fit_transform(job_text)
        _cache["job_vecs"] = load_embeddings("job_embeddings")
        _cache["vectorizer"], _cache["classifier"] = load_model()
    return _cache


def _z(x):
    """Put scores on a common scale (mean 0, spread 1)."""
    return (x - x.mean()) / (x.std() + 1e-9)


def predict_category(resume_text):
    r = _resources()
    X = r["vectorizer"].transform([preprocess_text(resume_text)])
    return r["classifier"].predict(X)[0]


def predict_top_categories(resume_text, n=3):
    """Return the n most likely categories (scores are not percentages)."""
    r = _resources()
    X = r["vectorizer"].transform([preprocess_text(resume_text)])
    scores = r["classifier"].decision_function(X)[0]
    classes = r["classifier"].classes_
    order = scores.argsort()[::-1][:n]
    return [(classes[i], float(scores[i])) for i in order]


def recommend_jobs(resume_text, k=5):
    """Rank jobs with hybrid scoring (semantic + TF-IDF) and add skill gaps."""
    r = _resources()
    text = resume_text[:2000]
    s_sem = r["job_vecs"] @ embed_texts([text])[0]
    s_tf = (r["job_tfidf"] @ r["tfidf"].transform([text]).T).toarray().ravel()
    order = np.argsort(-(_z(s_sem) + _z(s_tf)))[:k]

    results = []
    for i in order:
        row = r["jobs"].iloc[i]
        gap = skill_gap(resume_text, row["description"])
        results.append({
            "title": row["title"],
            "company": row["company_name"],
            "location": row["location"],
            "url": row["job_posting_url"],
            "description": row["description"],
            "score": round(float(s_sem[i]), 3),
            "skill_match_pct": gap["match_pct"],
            "matched": gap["matched"],
            "missing": gap["missing"],
        })
    return results