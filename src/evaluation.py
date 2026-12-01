import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

CATEGORY_KEYWORDS = {
    "ACCOUNTANT": ["accountant", "accounting", "audit", "bookkeep", "payroll"],
    "AVIATION": ["aviation", "aircraft", "pilot", "flight", "avionics"],
    "BANKING": ["bank", "teller", "loan", "mortgage", "credit"],
    "CHEF": ["chef", "cook", "kitchen", "culinary", "dishwasher"],
    "CONSTRUCTION": ["construction", "superintendent", "estimator", "carpenter", "foreman"],
    "DESIGNER": ["designer", "design", "creative", "graphic"],
    "FITNESS": ["fitness", "trainer", "gym", "coach", "wellness"],
    "HEALTHCARE": ["nurse", "clinical", "medical", "patient", "health"],
    "HR": ["hr ", "human resources", "recruit", "talent", "people"],
    "INFORMATION-TECHNOLOGY": ["software", "developer", "it ", "network", "system",
                               "data", "security", "analyst", "engineer"],
    "SALES": ["sales", "account executive", "business development", "retail"],
    "TEACHER": ["teacher", "instructor", "tutor", "education", "teaching"],
}


def is_relevant(title, keywords):
    title = " " + str(title).lower() + " "
    return any(k in title for k in keywords)


def _z(x):
    """Put scores on a common scale (mean 0, spread 1)."""
    return (x - x.mean()) / (x.std() + 1e-9)


def evaluate_matching(resumes_df, jobs, job_vecs, embed_fn,
                      per_category=30, k=5, seed=42, strip_head=100):
    """Precision@k for random, TF-IDF, semantic and hybrid matching."""
    titles = jobs["title"].tolist()
    job_text = jobs["title"] + ". " + jobs["description"].str[:1500]
    tfidf = TfidfVectorizer(stop_words="english", max_features=20000, sublinear_tf=True)
    job_tfidf = tfidf.fit_transform(job_text)

    rows = []
    for cat, kws in CATEGORY_KEYWORDS.items():
        sub = resumes_df[resumes_df["Category"].str.strip() == cat]
        if sub.empty:
            continue
        sub = sub.sample(min(per_category, len(sub)), random_state=seed)
        texts = [t[strip_head:2000] for t in sub["Resume"]]   # drop the job-title header
        vecs = embed_fn(texts)
        relevant = np.array([is_relevant(t, kws) for t in titles])

        sem, tf, hy = [], [], []
        for text, v in zip(texts, vecs):
            s_sem = job_vecs @ v
            s_tf = (job_tfidf @ tfidf.transform([text]).T).toarray().ravel()
            s_hy = _z(s_sem) + _z(s_tf)
            sem.append(relevant[np.argsort(-s_sem)[:k]].mean())
            tf.append(relevant[np.argsort(-s_tf)[:k]].mean())
            hy.append(relevant[np.argsort(-s_hy)[:k]].mean())

        rows.append({
            "category": cat,
            "relevant_jobs_in_pool": int(relevant.sum()),
            "random": round(relevant.mean(), 3),
            "tfidf": round(float(np.mean(tf)), 3),
            "semantic": round(float(np.mean(sem)), 3),
            "hybrid": round(float(np.mean(hy)), 3),
        })
    return pd.DataFrame(rows)