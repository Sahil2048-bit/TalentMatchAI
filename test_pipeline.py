from src.job_recommender import predict_category, recommend_jobs

resume = """Python developer with pandas, numpy, scikit-learn, SQL, Power BI and Git.
Built machine learning projects including classification models and dashboards.
Completed a data analyst internship. Skills: Python, SQL, Excel, data visualization."""

print("Predicted category:", predict_category(resume))
print()
for job in recommend_jobs(resume, k=5):
    print(f"{job['score']} | {job['title']} | {job['company']} | skills {job['skill_match_pct']}%")
    print("   missing:", job["missing"])