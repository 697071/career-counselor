"""
Loads the Career KB and provides skill-overlap matching.

A small synonym map stands in for semantic matching so "people management"
and "team leadership" are treated as the same skill without needing a
vector DB for a ~15-role KB. Swap in sentence-transformer embeddings here
if/when the KB grows large enough to need it (see README / architecture doc).
"""
from __future__ import annotations
import json
from pathlib import Path
from typing import List, Dict

KB_PATH = Path(__file__).parent / "kb" / "roles.json"

SKILL_SYNONYMS: Dict[str, List[str]] = {
    "communication": ["people skills", "interpersonal skills", "verbal communication"],
    "stakeholder_management": ["client management", "people management", "team leadership"],
    "hris_tools": ["workday", "sap successfactors", "hr software"],
    "ats_tools": ["applicant tracking system", "naukri", "linkedin recruiter"],
    "excel": ["ms excel", "spreadsheets", "google sheets"],
    "writing": ["content writing", "copywriting", "drafting"],
    "interviewing": ["conducting interviews", "screening candidates"],
    "process_documentation": ["sop writing", "documentation"],
    "conflict_resolution": ["mediation", "dispute resolution"],
}


def load_roles() -> List[dict]:
    with open(KB_PATH) as f:
        return json.load(f)


def normalize_skill(skill: str) -> str:
    skill = skill.strip().lower().replace(" ", "_")
    for canonical, synonyms in SKILL_SYNONYMS.items():
        normalized_synonyms = [s.lower().replace(" ", "_") for s in synonyms]
        if skill == canonical or skill in normalized_synonyms:
            return canonical
    return skill


def compute_overlap(user_skills: List[str], required_skills: List[str]) -> float:
    if not required_skills:
        return 0.0
    user_norm = {normalize_skill(s) for s in user_skills}
    required_norm = {normalize_skill(s) for s in required_skills}
    overlap = user_norm.intersection(required_norm)
    return round(100 * len(overlap) / len(required_norm), 1)


def missing_skills(user_skills: List[str], required_skills: List[str]) -> List[str]:
    user_norm = {normalize_skill(s) for s in user_skills}
    return [s for s in required_skills if normalize_skill(s) not in user_norm]
