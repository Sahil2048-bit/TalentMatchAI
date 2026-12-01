import numpy as np
from sentence_transformers import SentenceTransformer
from src.config import EMBEDDING_MODEL, MODELS_DIR

_model = None


def get_model():
    """Load the embedding model once (downloads ~90 MB the first time)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
        _model.max_seq_length = 256
    return _model


def embed_texts(texts, batch_size=32):
    """Convert a list of texts into normalised vectors."""
    return get_model().encode(
        list(texts), batch_size=batch_size,
        show_progress_bar=True, normalize_embeddings=True
    )


def save_embeddings(array, name):
    MODELS_DIR.mkdir(exist_ok=True)
    np.save(MODELS_DIR / f"{name}.npy", array)


def load_embeddings(name):
    return np.load(MODELS_DIR / f"{name}.npy")