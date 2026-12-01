from src.data_loader import load_resumes

resumes = load_resumes()
print("Shape:", resumes.shape)
print("Columns:", resumes.columns.tolist())
print(resumes["Category"].value_counts())