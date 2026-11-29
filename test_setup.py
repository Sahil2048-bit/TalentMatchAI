from src.config import GEMINI_API_KEY, BASE_DIR
import pandas, sklearn, spacy, sentence_transformers

print("Base dir:", BASE_DIR)
print("Gemini key loaded:", GEMINI_API_KEY is not None)
print("All libraries imported OK")