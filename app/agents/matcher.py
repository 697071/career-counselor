"""
Career Matcher Agent
Input:  UserProfile
Output: top-3 RoleMatch objects, ranked by a blend of two signals:

  1. Exact skill overlap (app/kb_loader.py)      -- precise, explainable
  2. Semantic similarity via Chroma vector search -- catches related
     experience that doesn't share exact skill strings (e.g. "training
     employees" semantically relates to "instructional design" even with
     zero literal skill-string overlap)

Matching is grounded in the Career KB (no hallucinated roles). The LLM's
only job here is to write the human-readable "why it fits" explanation --
the ranking itself is computed, not generated, so it's reproducible.
"""
from __future__ import annotations
from typing import List
from app.models import UserProfile, RoleMatch
from app.kb_loader import load_roles, compute_overlap
from app.vector_store import semantic_match
from app.llm import chat

# How much weight exact skill-overlap gets vs. semantic similarity.
# Overlap stays dominant because it's the explainable, ground-truth signal;
# semantic similarity is a supporting signal that surfaces roles a pure
# string match would miss.
OVERLAP_WEIGHT = 0.65
SEMANTIC_WEIGHT = 0.35

SYSTEM_PROMPT = """You are a Career Matcher agent. Given a user's background
and a candidate role, write ONE short, specific sentence explaining why
this role suits them. Be concrete -- reference their actual background.
Return ONLY the sentence, no extra text."""


def _background_bonus(profile: UserProfile, role: dict) -> float:
    """Small score bump if the user's stated domain background is in the
    role's transferable_from list -- rewards relevant prior experience
    beyond raw skill-string overlap."""
    if profile.domain_background and profile.domain_background in role.get("transferable_from", []):
        return 15.0
    return 0.0


def _profile_to_query_text(profile: UserProfile) -> str:
    """Builds the text Chroma will embed and search against -- richer
    than just the skill list, so semantic similarity has more to work with."""
    parts = [
        profile.domain_background or "",
        " ".join(profile.past_roles),
        " ".join(profile.current_skills),
        " ".join(profile.interests),
        profile.raw_input or "",
    ]
    return " ".join(p for p in parts if p)


def run(profile: UserProfile, top_n: int = 3) -> List[RoleMatch]:
    roles = load_roles()
    roles_by_id = {r["id"]: r for r in roles}

    query_text = _profile_to_query_text(profile)
    semantic_scores = dict(semantic_match(query_text, top_k=len(roles)))

    scored = []
    for role in roles:
        overlap = compute_overlap(profile.current_skills, role["required_skills"])
        bonus = _background_bonus(profile, role)
        if profile.remote_preference and not role.get("remote_friendly", True):
            bonus -= 10
        semantic_score = semantic_scores.get(role["id"], 0.0)

        combined_score = (
            OVERLAP_WEIGHT * overlap + SEMANTIC_WEIGHT * semantic_score + bonus
        )
        scored.append((combined_score, overlap, role))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_roles = scored[:top_n]

    matches = []
    for combined_score, overlap, role in top_roles:
        why = chat(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=(
                f"User background: domain={profile.domain_background}, "
                f"gap={profile.career_gap_years} years, skills={profile.current_skills}. "
                f"Role: {role['title']} - {role['description']}"
            ),
            mock_response=role["why_it_fits_template"],
        )
        matches.append(
            RoleMatch(
                role_id=role["id"],
                title=role["title"],
                category=role["category"],
                skill_overlap_pct=overlap,
                why_it_fits=why.strip(),
                estimated_ramp_up_weeks=role["ramp_up_weeks"],
                remote_friendly=role["remote_friendly"],
            )
        )
    return matches
