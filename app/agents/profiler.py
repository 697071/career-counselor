"""
Profiler Agent
Input:  free-text description of the user's background (chat or form)
Output: structured UserProfile (Pydantic), validated

In mock mode we still run a light rule-based extractor over the input so
the demo behaves sensibly for the sample user without needing API access.
In live mode the LLM does the extraction and we validate its JSON against
UserProfile before passing it downstream -- this is the safety net that
stops a malformed LLM response from corrupting the rest of the pipeline.
"""
from __future__ import annotations
import re
from app.models import UserProfile
from app.llm import chat, extract_json

SYSTEM_PROMPT = """You are a Profiler agent for a career counseling system.
Extract a structured profile from the user's free-text description.
Return ONLY a JSON object with these exact keys:
education, past_roles (list), domain_background, career_gap_years (number),
current_skills (list), interests (list), daily_study_hours (number),
remote_preference (bool), target_earn_within_months (number or null),
confidence_self_rating (1-5 integer or null).
No prose, no markdown fences, just the JSON object."""


def _mock_extract(raw_text: str) -> dict:
    """Simple rule-based fallback used when MOCK_LLM=true."""
    text = raw_text.lower()

    gap_match = re.search(r"(\d+)\s*(?:-|to)?\s*year", text)
    career_gap_years = float(gap_match.group(1)) if gap_match else 0.0

    hours_match = re.search(r"(\d+)\s*(?:-|to)?\s*(\d+)?\s*hour", text)
    if hours_match:
        if hours_match.group(2):
            daily_study_hours = (float(hours_match.group(1)) + float(hours_match.group(2))) / 2
        else:
            daily_study_hours = float(hours_match.group(1))
    else:
        daily_study_hours = 2.0

    months_match = re.search(r"(?:within|in)\s*(\d+)\s*month", text)
    target_earn_within_months = int(months_match.group(1)) if months_match else None

    domain_background = None
    past_roles = []
    for domain, keywords in {
        "hr": ["hr", "human resources", "recruit"],
        "finance": ["finance", "accounting", "banking"],
        "teaching": ["teach", "teacher", "education", "tutor"],
        "administration": ["admin", "office manager", "executive assistant"],
        "marketing": ["marketing", "content", "social media"],
        "sales": ["sales", "business development"],
    }.items():
        if any(k in text for k in keywords):
            domain_background = domain
            past_roles.append(domain)

    current_skills = []
    skill_keywords = [
        "communication", "excel", "interviewing", "writing", "organization",
        "stakeholder management", "process documentation", "conflict resolution",
    ]
    for skill in skill_keywords:
        if skill in text or skill.split()[0] in text:
            current_skills.append(skill)
    domain_default_skills = {
        "hr": ["communication", "stakeholder_management", "interviewing"],
        "teaching": ["communication", "facilitation", "content_design"],
        "finance": ["excel", "attention_to_detail", "process_documentation"],
        "administration": ["organization", "communication", "process_documentation"],
        "marketing": ["communication", "content_planning", "writing"],
        "sales": ["communication", "negotiation", "relationship_management"],
    }
    if domain_background in domain_default_skills:
        current_skills += domain_default_skills[domain_background]

    remote_preference = "remote" in text

    return {
        "education": None,
        "past_roles": past_roles,
        "domain_background": domain_background,
        "career_gap_years": career_gap_years,
        "current_skills": list(set(current_skills)),
        "interests": [],
        "daily_study_hours": daily_study_hours,
        "remote_preference": remote_preference if "remote" in text else True,
        "target_earn_within_months": target_earn_within_months,
        "confidence_self_rating": None,
    }


def run(raw_text: str) -> UserProfile:
    mock_data = _mock_extract(raw_text)
    response = chat(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=raw_text,
        mock_response=str(mock_data).replace("'", '"').replace("None", "null").replace("True", "true").replace("False", "false"),
    )
    try:
        data = extract_json(response)
    except Exception:
        data = mock_data  # safety net: never let a parse failure crash the pipeline

    data["raw_input"] = raw_text
    return UserProfile(**data)
