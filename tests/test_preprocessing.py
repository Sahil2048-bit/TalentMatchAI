from src.preprocessing import clean_text, preprocess_text


def test_clean_text_removes_links_emails_and_symbols():
    out = clean_text("Contact ME at john@mail.com https://x.com Python!!")
    assert out == "contact me at python"


def test_clean_text_keeps_cpp_and_csharp():
    assert clean_text("C++ and C# skills") == "c++ and c# skills"


def test_preprocess_text_removes_stopwords_and_lemmatizes():
    tokens = preprocess_text("The developers are building models").split()
    assert "the" not in tokens
    assert "developer" in tokens