import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI
from backend.routes import router

app = FastAPI(title="TalentMatchAI API", version="1.0")
app.include_router(router)