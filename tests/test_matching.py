import numpy as np
import pytest
from src.matching_engine import top_matches
from src.evaluation import is_relevant


def test_top_matches_ranks_by_similarity():
    job_vecs = np.array([[1.0, 0.0], [0.0, 1.0], [0.7071, 0.7071]])
    resume = np.array([1.0, 0.0])
    idx, scores = top_matches(resume, job_vecs, k=2)
    assert list(idx) == [0, 2]
    assert scores[0] == pytest.approx(1.0)


def test_is_relevant_checks_title_keywords():
    assert is_relevant("Head Chef", ["chef"])
    assert not is_relevant("Software Engineer", ["chef"])