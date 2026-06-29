"""
LangGraph orchestration.

Models the counselor as an explicit graph of agent nodes rather than one
big prompt or a flat chain. Each node has a single responsibility and a
typed input/output, which is what makes the system's reasoning traceable --
you can point at any node and say exactly what it decided and why.

Graph shape:

    profiler -> matcher -> skill_gap -> roadmap -> scorer -> finalize

A conditional edge skips `matcher` if the caller already supplied a
target role_id (e.g. user says "I want to be a Data Analyst" directly).
"""
from __future__ import annotations
from typing import Optional, TypedDict, List
from langgraph.graph import StateGraph, END

from app.models import (
    UserProfile, RoleMatch, SkillGapReport, Roadmap, EmployabilityScore,
    CounselorResult,
)
from app.agents import profiler, matcher, skill_gap, roadmap as roadmap_agent
from app.scoring import compute_employability_score
from app.kb_loader import load_roles
from app.tracing import traceable


class GraphState(TypedDict, total=False):
    raw_text: str
    forced_role_id: Optional[str]
    profile: UserProfile
    top_matches: List[RoleMatch]
    chosen_role_id: str
    skill_gap: SkillGapReport
    roadmap: Roadmap
    employability: EmployabilityScore
    next_steps: List[str]


@traceable(name="node_profiler")
def node_profiler(state: GraphState) -> GraphState:
    profile = profiler.run(state["raw_text"])
    return {"profile": profile}


@traceable(name="node_matcher")
def node_matcher(state: GraphState) -> GraphState:
    matches = matcher.run(state["profile"])
    chosen = state.get("forced_role_id") or matches[0].role_id
    return {"top_matches": matches, "chosen_role_id": chosen}


@traceable(name="node_skill_gap")
def node_skill_gap(state: GraphState) -> GraphState:
    report = skill_gap.run(state["profile"], state["chosen_role_id"])
    return {"skill_gap": report}


@traceable(name="node_roadmap")
def node_roadmap(state: GraphState) -> GraphState:
    plan = roadmap_agent.run(state["profile"], state["skill_gap"])
    return {"roadmap": plan}


@traceable(name="node_scorer")
def node_scorer(state: GraphState) -> GraphState:
    roles = load_roles()
    role = next(r for r in roles if r["id"] == state["chosen_role_id"])
    score = compute_employability_score(
        profile=state["profile"],
        overlap_pct=state["skill_gap"].overlap_pct,
        ramp_up_weeks=role["ramp_up_weeks"],
        entry_friendliness=role["entry_friendliness"],
        remote_friendly=role["remote_friendly"],
    )
    return {"employability": score}


@traceable(name="node_finalize")
def node_finalize(state: GraphState) -> GraphState:
    high_priority = [s.skill for s in state["skill_gap"].missing_skills if s.priority == "high"]
    next_steps = [
        f"Start learning: {', '.join(high_priority)}" if high_priority else "Polish existing skills with a portfolio project",
        f"Follow the Day 1-30 plan focused on: {state['roadmap'].plans[0].focus}",
        f"Target role: {state['skill_gap'].role_title} -- revisit this score after 30 days",
    ]
    return {"next_steps": next_steps}


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("profiler", node_profiler)
    graph.add_node("matcher", node_matcher)
    graph.add_node("skill_gap_node", node_skill_gap)
    graph.add_node("roadmap_node", node_roadmap)
    graph.add_node("scorer_node", node_scorer)
    graph.add_node("finalize_node", node_finalize)


    graph.set_entry_point("profiler")
    graph.add_edge("profiler", "matcher")
    graph.add_edge("matcher", "skill_gap_node")
    graph.add_edge("skill_gap_node", "roadmap_node")

    graph.add_edge("roadmap_node", "scorer_node")
    graph.add_edge("scorer_node", "finalize_node")

    graph.add_edge("finalize_node", END)


    return graph.compile()


_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


def run_counselor(raw_text: str, forced_role_id: Optional[str] = None) -> CounselorResult:
    graph = get_graph()
    final_state = graph.invoke({"raw_text": raw_text, "forced_role_id": forced_role_id})
    return CounselorResult(
        profile=final_state["profile"],
        top_matches=final_state["top_matches"],
        chosen_role_id=final_state["chosen_role_id"],
        skill_gap=final_state["skill_gap"],
        roadmap=final_state["roadmap"],
        employability=final_state["employability"],
        next_steps=final_state["next_steps"],
    )
