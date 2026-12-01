import time
from google import genai
from src.config import GEMINI_API_KEY, GEMINI_MODEL, GEMINI_FALLBACKS

_client = None


def get_client():
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is missing in .env")
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


RETRY_WORDS = ("429", "500", "502", "503", "504",
               "RESOURCE_EXHAUSTED", "UNAVAILABLE", "INTERNAL")


def ask_gemini(prompt, model=None):
    """Try the main model, then fallbacks. Retries briefly if busy."""
    first = model or GEMINI_MODEL
    models = [first] + [m for m in GEMINI_FALLBACKS if m != first]
    last_error = None
    for m in models:
        for attempt in range(2):
            try:
                response = get_client().models.generate_content(
                    model=m, contents=prompt
                )
                return response.text
            except Exception as e:
                last_error = e
                text = str(e)
                if "404" in text or "NOT_FOUND" in text:
                    break                     # wrong model name, try the next one
                if any(w in text for w in RETRY_WORDS):
                    time.sleep(3 * (attempt + 1))
                    continue
                raise
    return f"Gemini is busy right now ({type(last_error).__name__}). Please try again in a minute."


def resume_feedback(resume_text, job_title, job_description, matched, missing):
    prompt = f"""You are a friendly career coach for a student.

JOB TITLE: {job_title}
JOB DESCRIPTION (shortened): {job_description[:2000]}

RESUME (shortened): {resume_text[:3000]}

SKILLS THE RESUME HAS FOR THIS JOB: {", ".join(matched) or "none found"}
SKILLS THE JOB WANTS THAT THE RESUME LACKS: {", ".join(missing) or "none found"}

Write, in simple English and under 200 words:
1. Fit: one sentence on how well this resume fits the job.
2. Top 3 improvements to the resume for this job.
3. A 2-week learning plan for the most important missing skills.
Use only facts from the resume. Do not invent experience."""
    return ask_gemini(prompt)