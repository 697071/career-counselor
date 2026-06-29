"""
FastAPI layer over the LangGraph pipeline.
Exists so the same counselor logic can be consumed by any frontend
(Streamlit now, React/Next.js later) or by other systems via HTTP.

Run with: uvicorn app.main:app --reload
Docs at:  http://127.0.0.1:8000/docs
"""
from __future__ import annotations
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.graph import run_counselor
from app.models import CounselorResult
from app.kb_loader import load_roles

app = FastAPI(title="SheStarts AI Career Counselor", version="0.1.0")


class AssessRequest(BaseModel):
    raw_text: str
    forced_role_id: Optional[str] = None


@app.get("/")
def root():
    return {"status": "ok", "service": "SheStarts AI Career Counselor"}


@app.get("/roles")
def list_roles():
    return load_roles()


@app.post("/assess", response_model=CounselorResult)
def assess(req: AssessRequest):
    try:
        return run_counselor(req.raw_text, forced_role_id=req.forced_role_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
