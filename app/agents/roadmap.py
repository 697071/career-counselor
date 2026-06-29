"""
Roadmap Agent
Input:  UserProfile + SkillGapReport
Output: 30/60/90 day Roadmap

The LLM fleshes out goals/milestones in natural language, but the
*structure* (3 periods, priority-ordered skill sequencing) is enforced by
code so the roadmap always covers high-priority gaps first regardless of
what the LLM returns.
"""
from __future__ import annotations
from app.models import UserProfile, SkillGapReport, Roadmap, RoadmapWeekPlan
from app.llm import chat, extract_json

SYSTEM_PROMPT = """You are a Roadmap agent for a career counselor. Given a
list of skills to learn (ordered by priority) and a daily study-hour
budget, write a JSON object with exactly this shape:
{
  "day_1_30": {"focus": "...", "goals": ["...", "..."], "milestones": ["..."]},
  "day_31_60": {"focus": "...", "goals": ["...", "..."], "milestones": ["..."]},
  "day_61_90": {"focus": "...", "goals": ["...", "..."], "milestones": ["..."]}
}
Be specific and practical. Sequence foundational skills in the first 30
days, applied/practice skills in days 31-60, and job-readiness activities
(portfolio, mock interviews, applications) in days 61-90.
Return ONLY the JSON object."""


def _mock_roadmap(role_title: str, ordered_missing: list) -> dict:
    high = ordered_missing[:2] or ["core role fundamentals"]
    mid = ordered_missing[2:4] or ["applied practice projects"]
    return {
        "day_1_30": {
            "focus": f"Foundations for {role_title}",
            "goals": [f"Learn basics of {s}" for s in high]
            + ["Complete 1 short online course covering core tools"],
            "milestones": ["Finish foundational course", "Build a simple practice project"],
        },
        "day_31_60": {
            "focus": "Applied practice",
            "goals": [f"Apply {s} in a mock/real scenario" for s in mid]
            + ["Build 1-2 portfolio artifacts (case study, sample work)"],
            "milestones": ["Portfolio piece #1 complete", "Get feedback from a mentor/peer"],
        },
        "day_61_90": {
            "focus": "Job readiness",
            "goals": [
                "Update resume and LinkedIn with new skills",
                "Apply to 15-20 relevant remote roles",
                "Complete 2-3 mock interviews",
            ],
            "milestones": ["Resume finalized", "First interviews scheduled"],
        },
    }


def run(profile: UserProfile, gap_report: SkillGapReport) -> Roadmap:
    ordered_missing = [
        item.skill for item in sorted(
            gap_report.missing_skills,
            key=lambda x: {"high": 0, "medium": 1, "low": 2}[x.priority],
        )
    ]

    response = chat(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=(
            f"Role: {gap_report.role_title}. Missing skills in priority order: "
            f"{ordered_missing}. Daily study hours: {profile.daily_study_hours}. "
            f"Target to start earning within: {profile.target_earn_within_months} months."
        ),
        mock_response=str(_mock_roadmap(gap_report.role_title, ordered_missing)).replace("'", '"'),
    )
    try:
        data = extract_json(response)
    except Exception:
        data = _mock_roadmap(gap_report.role_title, ordered_missing)

    plans = [
        RoadmapWeekPlan(period="Day 1-30", **data["day_1_30"]),
        RoadmapWeekPlan(period="Day 31-60", **data["day_31_60"]),
        RoadmapWeekPlan(period="Day 61-90", **data["day_61_90"]),
    ]
    return Roadmap(role_title=gap_report.role_title, plans=plans)
