import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

for pkg in ["stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()


def clean_text(text):
    """Remove noise and lowercase the text."""
    text = str(text)
    text = re.sub(r"http\S+|www\S+", " ", text)   # links
    text = re.sub(r"\S+@\S+", " ", text)          # emails
    text = re.sub(r"[^\x00-\x7F]+", " ", text)    # weird symbols
    text = text.lower()
    text = re.sub(r"[^a-z+# ]", " ", text)        # keep letters, c++ and c#
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_dataframe(df):
    """Full pipeline: remove duplicates, clean, lemmatize."""
    df = df.copy()
    df["Category"] = df["Category"].str.strip()
    df = df.drop_duplicates(subset="Resume").reset_index(drop=True)
    cleaned = df["Resume"].apply(clean_text)
    df["clean_resume"] = cleaned.apply(
        lambda t: " ".join(
            lemmatizer.lemmatize(w) for w in t.split()
            if w not in STOP_WORDS and len(w) > 1
        )
    )
    return df
def preprocess_text(text):
    """Clean one resume text the same way as the training data."""
    cleaned = clean_text(text)
    return " ".join(
        lemmatizer.lemmatize(w) for w in cleaned.split()
        if w not in STOP_WORDS and len(w) > 1
    )