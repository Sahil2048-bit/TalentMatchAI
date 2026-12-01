from src.gemini_service import resume_feedback

text = "Python developer with pandas, scikit-learn, SQL, Power BI, Git and machine learning projects."
print(resume_feedback(
    text, "Python Developer with AI/ML",
    "Build machine learning models using Python, pandas, SQL and Django.",
    ["python", "pandas", "sql"], ["django", "tableau"]))