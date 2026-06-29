"""
Pydantic models shared across the pipeline.
Keeping these strict is what lets the LLM's free-text output become
something the deterministic scorer and roadmap generator can trust.
"""
from __future__ import annotations
from typing import List, Optional
from pydantic import BaseModel, Field


class UserProfile(BaseModel):
    name: Optional[str] = None
    education: Optional[str] = None
    past_roles: List[str] = Field(default_factory=list)
    domain_background: Optional[str] = None  # e.g. "hr", "finance", "teaching"
    career_gap_years: float = 0
    current_skills: List[str] = Field(default_factory=list)
    interests: List[str] = Field(default_factory=list)
    daily_study_hours: float = 2.0
    remote_preference: bool = True
    target_earn_within_months: Optional[int] = None
    confidence_self_rating: Optional[int] = None  # 1-5, optional self-report
    raw_input: Optional[str] = None  # original free-text, kept for traceability


class RoleMatch(BaseModel):
    role_id: str
    title: str
    category: str
    skill_overlap_pct: float
    why_it_fits: str
    estimated_ramp_up_weeks: int
    remote_friendly: bool


class SkillGapItem(BaseModel):
    skill: str
    have_it: bool
    priority: str  # "high" | "medium" | "low"


class SkillGapReport(BaseModel):
    role_id: str
    role_title: str
    have_skills: List[str]
    missing_skills: List[SkillGapItem]
    overlap_pct: float


class RoadmapWeekPlan(BaseModel):
    period: str  # "Day 1-30", "Day 31-60", "Day 61-90"
    focus: str
    goals: List[str]
    milestones: List[str]


class Roadmap(BaseModel):
    role_title: str
    plans: List[RoadmapWeekPlan]


class EmployabilityScoreBreakdown(BaseModel):
    skill_match: float
    goal_timeline_realism: float
    time_investment: float
    career_gap_recency: float
    market_accessibility: float
    confidence_readiness: float


class EmployabilityScore(BaseModel):
    total_score: float
    band: str  # "Ready Now" | "Ready Soon" | "Needs Foundation" | "Needs Significant Prep"
    breakdown: EmployabilityScoreBreakdown
    explanation: str


class CounselorResult(BaseModel):
    profile: UserProfile
    top_matches: List[RoleMatch]
    chosen_role_id: str
    skill_gap: SkillGapReport
    roadmap: Roadmap
    employability: EmployabilityScore
    next_steps: List[str]
