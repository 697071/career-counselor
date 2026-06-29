"""
Eval set for the Career Counselor pipeline.

This is what makes "AI/ML Thinking" demonstrable rather than just
asserted: a small set of representative user profiles with expected
outcome RANGES (not exact values, since LLM-narrated text varies) that
the deterministic parts of the pipeline must satisfy every run.

Run with:  pytest tests/test_eval.py -v
"""
import pytest
from app.graph import run_counselor

# Each case: (description, raw_text, expected_role_id_options, expected_band_options)
EVAL_CASES = [
    (
        "Assignment's sample user: HR background, 5yr gap, remote, 3mo goal",
        "I have a 5 year career gap. I previously worked in HR. I want remote "
        "work. I can study 2-3 hours daily. I want to earn within 3 months.",
        ["technical_recruiter", "hr_ops_coordinator", "people_ops_generalist",
         "virtual_executive_assistant"],
        ["Ready Now", "Ready Soon"],
    ),
    (
        "Long gap, no clear domain, low study time, ambitious timeline -- should score low",
        "I have a 10 year career gap and haven't worked before. I can only "
        "study 30 minutes a day. I want to earn within 1 month.",
        None,  # role is less predictable here; we only check the band
        ["Needs Foundation", "Needs Significant Prep"],
    ),
    (
        "Recent grad, no gap, high study time, realistic timeline -- should score high",
        "I just finished my degree, no career gap. I can study 6 hours a day. "
        "I want remote work and I'm aiming to start earning in 6 months.",
        None,
        ["Ready Now", "Ready Soon"],
    ),
    (
        "Teaching background, wants remote, moderate gap",
        "I was a school teacher for 8 years before a 3 year career gap. "
        "I want remote work, can study 2 hours a day, hoping to earn within 4 months.",
        ["instructional_designer", "ux_researcher", "content_writer",
         "social_media_manager", "scrum_master_associate"],
        ["Ready Soon", "Ready Now", "Needs Foundation"],
    ),
]


@pytest.mark.parametrize(
    "description,raw_text,expected_roles,expected_bands", EVAL_CASES
)
def test_pipeline_output_within_expected_range(description, raw_text, expected_roles, expected_bands):
    result = run_counselor(raw_text)

    # 1. Pipeline must always produce a complete, valid result
    assert result.top_matches, f"[{description}] no role matches returned"
    assert result.skill_gap is not None
    assert result.roadmap.plans and len(result.roadmap.plans) == 3
    assert 0 <= result.employability.total_score <= 100

    # 2. If we have a strong prior on the right role family, check it
    if expected_roles:
        assert result.chosen_role_id in expected_roles, (
            f"[{description}] expected role in {expected_roles}, "
            f"got {result.chosen_role_id}"
        )

    # 3. Employability band must land in the expected range
    assert result.employability.band in expected_bands, (
        f"[{description}] expected band in {expected_bands}, "
        f"got {result.employability.band} (score={result.employability.total_score})"
    )


def test_employability_score_is_deterministic():
    """Same input must always produce the same score -- this is the whole
    point of NOT using an LLM for scoring."""
    raw_text = (
        "I have a 5 year career gap. I previously worked in HR. I want "
        "remote work. I can study 2-3 hours daily. I want to earn within 3 months."
    )
    result1 = run_counselor(raw_text)
    result2 = run_counselor(raw_text)
    assert result1.employability.total_score == result2.employability.total_score
    assert result1.employability.band == result2.employability.band


def test_roadmap_prioritizes_high_priority_skills_first():
    """Day 1-30 plan should target the highest-priority missing skills."""
    raw_text = (
        "I have a 5 year career gap. I previously worked in HR. I want "
        "remote work. I can study 2-3 hours daily."
    )
    result = run_counselor(raw_text)
    high_priority_skills = [
        s.skill for s in result.skill_gap.missing_skills if s.priority == "high"
    ]
    if high_priority_skills:
        day1_30_text = " ".join(result.roadmap.plans[0].goals).lower()
        assert any(skill.replace("_", " ") in day1_30_text for skill in high_priority_skills), (
            "High-priority missing skills should appear in the Day 1-30 plan"
        )
