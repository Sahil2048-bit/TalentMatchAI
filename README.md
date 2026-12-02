# 🎯 TalentMatchAI

An end-to-end NLP and machine learning project. Upload a resume and TalentMatchAI finds matching jobs, shows which skills you have and which you are missing, and writes personalised career advice with the Gemini API.

<!-- After you add a screenshot (use a sample resume, not a real one), save it as docs/app.png and remove the arrows around the next line:
![App screenshot](docs/app.png)
-->

## Features

- Upload a PDF, DOCX or TXT resume, or paste the text
- Resume category prediction (TF-IDF + Linear SVM)
- Job recommendations from 5,000 real LinkedIn postings using **hybrid retrieval** (sentence embeddings + TF-IDF)
- Skill-gap analysis: skills you have vs. skills each job asks for
- Personalised advice from Gemini: resume improvements and a 2-week learning plan
- Streamlit web app

## How it works

```
Resume (PDF / DOCX / TXT)
        │
        ▼
Text extraction and cleaning  ──►  Category prediction (TF-IDF + Linear SVM)
        │
        ▼
Hybrid job ranking: sentence embeddings (all-MiniLM-L6-v2) + TF-IDF
        │
        ▼
Skill-gap analysis (rule-based skill list)
        │
        ▼
Gemini API: fit summary, resume tips, learning plan
```

## Results

### Resume classification

24 categories, 2,482 unique resumes (duplicates removed), 80/20 stratified train/test split, scores on the held-out test set.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.66 | 0.62 |
| **Linear SVM (final, C=5)** | **0.72** | **0.68** |

### Job retrieval

Precision@5 averaged over 11 resume categories (those with at least 20 relevant jobs in the job sample). A recommended job counts as relevant if its title contains a keyword for the resume's category. This is an automatic **proxy test**, not human-labelled relevance.

| Method | Precision@5 |
|---|---|
| Random | 0.04 |
| TF-IDF | 0.46 |
| Sentence embeddings | 0.44 |
| **Hybrid (final)** | **0.48** |

All three methods are far better than random. The hybrid ranker is slightly better than either one alone, and each single method wins in different categories.

## Tech stack

Python, pandas, scikit-learn, NLTK, sentence-transformers, Streamlit, Gemini API (`google-genai`), pytest

## Project structure

```
TalentMatchAI/
├── src/            preprocessing, classifier, embeddings, matching, skills, Gemini service
├── frontend/       Streamlit app
├── notebooks/      01 exploration, 02 preprocessing, 03 classification,
│                   04 semantic matching, 05 evaluation
├── tests/          pytest tests
├── backend/        API (work in progress)
└── requirements.txt
```

## Setup

```bash
git clone <your-repo-url>
cd TalentMatchAI
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
python -m pip install -r requirements.txt
```

Create a `.env` file in the main folder (copy `.env.example`) and add your own free key from Google AI Studio:

```
GEMINI_API_KEY=your_key_here
```

### Data (not included in this repository)

1. Download the **Resume Dataset** (`Resume.csv`, LiveCareer resumes) from Kaggle and place it in `data/raw/`.
2. Download the **LinkedIn Job Postings** dataset (`postings.csv`) from Kaggle and place it in `data/raw/`.

### Build the data and model files

Run the notebooks in order. They create the files the app needs.

| Notebook | Creates |
|---|---|
| `02_data_preprocessing` | `data/processed/resumes_clean.csv` |
| `03_resume_classification` | `models/resume_classifier.pkl` |
| `04_semantic_matching` | `data/processed/jobs_sample.csv` and `models/job_embeddings.npy` |

`01` (exploration) and `05` (evaluation) are for analysis.

### Run the app

```bash
python -m streamlit run frontend/app.py
```

### Run the tests

```bash
python -m pytest -q
```

## Limitations

- The resume dataset has no Data Science category, so category predictions are rough hints.
- The retrieval test is a keyword proxy, not human-labelled relevance.
- Skill extraction uses a fixed skill list, so skills outside the list are missed, and "skills match %" only counts skills the list knows.
- The job data is a random sample of 5,000 postings.

## Roadmap

- [ ] FastAPI backend (`/analyze`, `/advice`)
- [ ] Dockerfile
- [ ] Online deployment

## Privacy

Resume text sent to the Gemini free tier may be used by Google to improve its products. Use sample resumes when testing. Never commit your `.env` file or real resumes.
