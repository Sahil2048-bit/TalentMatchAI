from src.skill_extractor import extract_skills, skill_gap


def test_extract_basic_skills():
    found = extract_skills("I know Python, SQL and Machine Learning")
    assert {"python", "sql", "machine learning"} <= found


def test_java_is_not_found_inside_javascript():
    found = extract_skills("javascript developer")
    assert "javascript" in found
    assert "java" not in found


def test_cpp_and_csharp():
    assert {"c++", "c#"} <= extract_skills("C++ and C# experience")


def test_skill_gap_lists_matched_and_missing():
    gap = skill_gap("python sql", "python docker aws")
    assert gap["matched"] == ["python"]
    assert gap["missing"] == ["aws", "docker"]
    assert gap["match_pct"] == 33


def test_skill_gap_with_no_known_job_skills():
    gap = skill_gap("python", "nothing relevant here")
    assert gap["match_pct"] == 0
    assert gap["matched"] == []