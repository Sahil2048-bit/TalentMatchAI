from fastapi import APIRouter
from backend.schemas import (AnalyzeRequest, AnalyzeResponse, JobResult,
                             AdviceRequest, AdviceResponse)
from src.job_recommender import predict_top_categories, recommend_jobs
from src.gemini_service import resume_feedback

router = APIRouter()


def _s(value):
    """Missing values from pandas become None."""
    return value if isinstance(value, str) else None


@router.get("/health")
def health():
    return {"status": "ok"}


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    categories = [name for name, _ in predict_top_categories(req.resume_text)]
    jobs = [
        JobResult(
            title=j["title"], company=_s(j["company"]), location=_s(j["location"]),
            url=_s(j["url"]), score=j["score"], skill_match_pct=j["skill_match_pct"],
            matched=j["matched"], missing=j["missing"],
        )
        for j in recommend_jobs(req.resume_text, req.k)
    ]
    return AnalyzeResponse(categories=categories, jobs=jobs)


@router.post("/advice", response_model=AdviceResponse)
def advice(req: AdviceRequest):
    text = resume_feedback(req.resume_text, req.job_title, req.job_description,
                           req.matched, req.missing)
    return AdviceResponse(advice=text)