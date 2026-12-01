import numpy as np


def top_matches(resume_vec, job_vecs, k=5):
    """Return indexes and scores of the k most similar jobs."""
    scores = job_vecs @ resume_vec        # cosine similarity (vectors are normalised)
    best = np.argsort(-scores)[:k]
    return best, scores[best]