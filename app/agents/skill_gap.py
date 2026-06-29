"""
Skill Gap Agent
Input:  UserProfile + chosen role_id
Output: SkillGapReport -- have vs missing skills, with priority tags

Priority tagging is rule-based (first 2 missing skills = high priority,
rest = medium) rather than LLM-decided, so it's consistent across runs.
"""
from __future__ import annotations
from app.models import UserProfile, SkillGapReport, SkillGapItem
from app.kb_loader import load_roles, compute_overlap, missing_skills, normalize_skill


def run(profile: UserProfile, role_id: str) -> SkillGapReport:
    roles = load_roles()
    role = next((r for r in roles if r["id"] == role_id), None)
    if role is None:
        raise ValueError(f"Unknown role_id: {role_id}")

    required = role["required_skills"]
    overlap_pct = compute_overlap(profile.current_skills, required)
    missing = missing_skills(profile.current_skills, required)
    have = [s for s in required if s not in missing]

    gap_items = []
    for i, skill in enumerate(missing):
        priority = "high" if i < 2 else ("medium" if i < 4 else "low")
        gap_items.append(SkillGapItem(skill=skill, have_it=False, priority=priority))

    return SkillGapReport(
        role_id=role_id,
        role_title=role["title"],
        have_skills=have,
        missing_skills=gap_items,
        overlap_pct=overlap_pct,
    )
