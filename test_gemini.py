from src.gemini_service import get_client

models = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite",
          "gemini-2.5-flash-lite", "gemini-2.5-flash",
          "gemini-3.5-flash", "gemini-3.6-flash"]

for m in models:
    try:
        r = get_client().models.generate_content(
            model=m, contents="Say hello in 5 words")
        print("OK  ", m, "->", r.text.strip())
    except Exception as e:
        print("FAIL", m, "->", str(e)[:80])