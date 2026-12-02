from typing import List, Optional
from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    resume_text: str = Field(..., min_length=50)
    k: int = Field(5, ge=1, le=20)


class JobResult(BaseModel):
    title: str
    company: Optional[str] = None
    location: Optional[str] = None
    url: Optional[str] = None
    score: float
    skill_match_pct: int
    matched: List[str]
    missing: List[str]


class AnalyzeResponse(BaseModel):
    categories: List[str]
    jobs: List[JobResult]


class AdviceRequest(BaseModel):
    resume_text: str = Field(..., min_length=50)
    job_title: str
    job_description: str = ""
    matched: List[str] = []
    missing: List[str] = []


class AdviceResponse(BaseModel):
    advice: str