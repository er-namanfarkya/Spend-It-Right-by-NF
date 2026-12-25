"""
FastAPI backend for Spend It Right (Live2.ai · EnCode 2027).
Serves the interactive AI-native UI and exposes real-time OR-Tools re-optimization endpoints.

Run locally:
    uvicorn server:app --reload --port 8000
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.orchestrator import CreatorCandidate, parse_goal_text, solve_campaign_plan

app = FastAPI(title="Spend It Right — AI-Native Creator Campaign Co-Pilot", version="1.0.0")

BUNDLE_PATH = ROOT / "artifacts" / "bundle.json"
WEB_DIR = ROOT / "web"


def _load_bundle() -> dict:
    return json.loads(BUNDLE_PATH.read_text(encoding="utf-8"))


class PlanRequest(BaseModel):
    goal: str = "We are launching a sunscreen for college students and we have ₹10 lakh"
    budget_inr: Optional[int] = None
    exclude_ids: List[str] = []
    force_include_ids: List[str] = []


@app.get("/api/bundle")
def get_bundle():
    return JSONResponse(_load_bundle())


@app.post("/api/plan")
def create_plan(req: PlanRequest):
    bundle = _load_bundle()
    parsed = parse_goal_text(req.goal, default_budget=req.budget_inr or 1_000_000)
    budget = req.budget_inr if req.budget_inr is not None else parsed["budget_inr"]

    candidates = [CreatorCandidate(**c) for c in bundle["candidates"]]
    # Re-score relevance based on newly inferred topics
    topics = parsed["inferred_topics"]
    for c in candidates:
        if c.primary_topic in topics:
            c.topic_relevance = 1.25
        else:
            c.topic_relevance = 0.85

    plan = solve_campaign_plan(
        candidates=candidates,
        budget_inr=budget,
        exclude_ids=req.exclude_ids,
        force_include_ids=req.force_include_ids,
        min_creators=3,
    )
    return JSONResponse({
        "parsed_goal": parsed,
        "plan": plan,
        "data_source": bundle["data_source"],
    })


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_home():
    index_path = WEB_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return JSONResponse({"message": "Run `python3 src/build_web_app.py` to build web/index.html"})
