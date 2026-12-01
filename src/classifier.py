import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from src.config import MODELS_DIR


def split_data(df, test_size=0.2, seed=42):
    """Split into train and test, keeping category balance."""
    return train_test_split(
        df["clean_resume"], df["Category"],
        test_size=test_size, random_state=seed, stratify=df["Category"]
    )


def make_vectorizer():
    """Turns text into numbers (TF-IDF)."""
    return TfidfVectorizer(max_features=5000, ngram_range=(1, 2), sublinear_tf=True)


def train_model(X_train, y_train, model=None):
    vectorizer = make_vectorizer()
    X_vec = vectorizer.fit_transform(X_train)
    model = model or LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_vec, y_train)
    return vectorizer, model


def evaluate(vectorizer, model, X_test, y_test):
    preds = model.predict(vectorizer.transform(X_test))
    print("Accuracy:", round(accuracy_score(y_test, preds), 4))
    print("Macro F1:", round(f1_score(y_test, preds, average="macro"), 4))
    print(classification_report(y_test, preds))
    return preds


def save_model(vectorizer, model, name="resume_classifier"):
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "model": model}, MODELS_DIR / f"{name}.pkl")
    print("Model saved.")


def load_model(name="resume_classifier"):
    data = joblib.load(MODELS_DIR / f"{name}.pkl")
    return data["vectorizer"], data["model"]