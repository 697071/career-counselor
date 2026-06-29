"""
Deterministic Employability Scoring Framework.

Deliberately NOT an LLM call: scores must be reproducible and defensible.
The LLM is only used afterward (see agents/roadmap.py / graph.py) to narrate
the result in natural language -- the number itself always comes from here.

Weights (sum to 100):
  Skill match               30%
  Goal-timeline realism      20%
  Time investment            15%
  Career-gap recency         15%
  Market accessibility       10%
  Confidence / readiness     10%
"""
from __future__ import annotations
import math
from app.models import EmployabilityScore, EmployabilityScoreBreakdown, UserProfile

WEIGHTS = {
    "skill_match": 0.30,
    "goal_timeline_realism": 0.20,
    "time_investment": 0.15,
    "career_gap_recency": 0.15,
    "market_accessibility": 0.10,
    "confidence_readiness": 0.10,
}


def score_skill_match(overlap_pct: float) -> float:
    return overlap_pct  # already 0-100


def score_goal_timeline_realism(target_months: float | None, ramp_up_weeks: int) -> float:
    """How realistic is the user's stated earn-by goal vs the role's typical ramp-up?"""
    if target_months is None:
        return 60.0  # neutral score if no goal stated
    target_weeks = target_months * 4.33
    if target_weeks >= ramp_up_weeks:
        return 100.0
    ratio = target_weeks / ramp_up_weeks
    return round(max(0.0, ratio * 100), 1)


def score_time_investment(daily_hours: float, ramp_up_weeks: int) -> float:
    """More daily study time relative to a role's typical ramp-up = higher score.
    Baseline assumption: 2 hrs/day is what the KB's ramp_up_weeks figures assume."""
    baseline_hours = 2.0
    ratio = daily_hours / baseline_hours
    score = min(100.0, 50 + 25 * math.log2(max(ratio, 0.25) + 0.01) * 2)
    return round(max(0.0, min(100.0, score)), 1)


def score_career_gap_recency(gap_years: float) -> float:
    """Longer gaps reduce score, but with diminishing penalty (decay, not cliff)."""
    if gap_years <= 0:
        return 100.0
    score = 100 * math.exp(-0.12 * gap_years)
    return round(max(20.0, score), 1)  # floor at 20 -- a gap alone never zeroes someone out


def score_market_accessibility(entry_friendliness: str, remote_friendly: bool, wants_remote: bool) -> float:
    base = {"high": 90, "medium": 65, "low": 40}.get(entry_friendliness, 60)
    if wants_remote and not remote_friendly:
        base -= 25
    return round(max(0.0, min(100.0, base)), 1)


def score_confidence_readiness(self_rating: int | None) -> float:
    if self_rating is None:
        return 60.0  # neutral default
    return round((self_rating / 5) * 100, 1)


def compute_employability_score(
    profile: UserProfile,
    overlap_pct: float,
    ramp_up_weeks: int,
    entry_friendliness: str,
    remote_friendly: bool,
) -> EmployabilityScore:
    breakdown = EmployabilityScoreBreakdown(
        skill_match=score_skill_match(overlap_pct),
        goal_timeline_realism=score_goal_timeline_realism(
            profile.target_earn_within_months, ramp_up_weeks
        ),
        time_investment=score_time_investment(profile.daily_study_hours, ramp_up_weeks),
        career_gap_recency=score_career_gap_recency(profile.career_gap_years),
        market_accessibility=score_market_accessibility(
            entry_friendliness, remote_friendly, profile.remote_preference
        ),
        confidence_readiness=score_confidence_readiness(profile.confidence_self_rating),
    )

    total = (
        breakdown.skill_match * WEIGHTS["skill_match"]
        + breakdown.goal_timeline_realism * WEIGHTS["goal_timeline_realism"]
        + breakdown.time_investment * WEIGHTS["time_investment"]
        + breakdown.career_gap_recency * WEIGHTS["career_gap_recency"]
        + breakdown.market_accessibility * WEIGHTS["market_accessibility"]
        + breakdown.confidence_readiness * WEIGHTS["confidence_readiness"]
    )
    total = round(total, 1)

    if total >= 75:
        band = "Ready Now"
    elif total >= 55:
        band = "Ready Soon"
    elif total >= 35:
        band = "Needs Foundation"
    else:
        band = "Needs Significant Prep"

    explanation = _build_explanation(breakdown, band)

    return EmployabilityScore(
        total_score=total, band=band, breakdown=breakdown, explanation=explanation
    )


def _build_explanation(b: EmployabilityScoreBreakdown, band: str) -> str:
    strongest = max(b.model_dump(), key=b.model_dump().get)
    weakest = min(b.model_dump(), key=b.model_dump().get)
    label_map = {
        "skill_match": "current skill overlap with the role",
        "goal_timeline_realism": "how realistic your earn-by-when goal is",
        "time_investment": "your daily study time relative to what's typically needed",
        "career_gap_recency": "how recent your work experience is",
        "market_accessibility": "how accessible this role is in the remote/entry-level market",
        "confidence_readiness": "your self-reported readiness",
    }
    return (
        f"This places you in the '{band}' band. Your strongest factor is "
        f"{label_map[strongest]} ({b.model_dump()[strongest]}/100). The area "
        f"with the most room to grow is {label_map[weakest]} "
        f"({b.model_dump()[weakest]}/100) -- closing that gap will move your "
        f"score up the fastest."
    )
