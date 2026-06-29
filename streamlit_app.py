"""
Streamlit demo UI for the SheStarts AI Career Counselor.

Run with: streamlit run streamlit_app.py

Imports the LangGraph pipeline directly (no need to run the FastAPI
server separately for the demo) -- both surfaces share the exact same
underlying agents/graph in app/.
"""
import streamlit as st
import plotly.graph_objects as go

from app.graph import run_counselor
from app.kb_loader import load_roles

st.set_page_config(page_title="SheStarts AI Career Counselor", page_icon="💼", layout="wide")

st.title("💼 SheStarts AI Career Counselor")
st.caption("Personalized, explainable career guidance for women restarting their careers.")

with st.sidebar:
    st.header("About this demo")
    st.write(
        "This prototype runs a multi-agent pipeline (Profiler → Matcher → "
        "Skill Gap → Roadmap → Employability Scorer) grounded in a curated "
        "career knowledge base, so recommendations are explainable rather "
        "than freeform LLM guesses."
    )
    st.divider()
    st.write("**Try the sample user from the assignment:**")
    if st.button("Load sample user"):
        st.session_state["raw_text"] = (
            "I have a 5 year career gap. I previously worked in HR. "
            "I want remote work. I can study 2-3 hours daily. "
            "I want to earn within 3 months."
        )

raw_text = st.text_area(
    "Tell us about your background, goals, and availability",
    value=st.session_state.get("raw_text", ""),
    height=120,
    placeholder=(
        "e.g. I have a 5 year career gap. I previously worked in HR. "
        "I want remote work. I can study 2-3 hours daily. "
        "I want to earn within 3 months."
    ),
)

roles = load_roles()
role_titles = {r["title"]: r["id"] for r in roles}
forced_choice = st.selectbox(
    "Already have a target role in mind? (optional)",
    options=["Let the AI recommend"] + list(role_titles.keys()),
)
forced_role_id = None if forced_choice == "Let the AI recommend" else role_titles[forced_choice]

if st.button("Get my career assessment", type="primary"):
    if not raw_text.strip():
        st.warning("Please describe your background first.")
    else:
        with st.spinner("Running the counselor pipeline..."):
            result = run_counselor(raw_text, forced_role_id=forced_role_id)
        st.session_state["result"] = result

if "result" in st.session_state:
    result = st.session_state["result"]

    st.divider()
    st.subheader("🎯 Recommended Career Paths")
    cols = st.columns(len(result.top_matches))
    for col, m in zip(cols, result.top_matches):
        with col:
            highlight = " ⭐" if m.role_id == result.chosen_role_id else ""
            st.markdown(f"**{m.title}{highlight}**")
            st.write(f"Skill overlap: {m.skill_overlap_pct}%")
            st.write(f"Ramp-up: ~{m.estimated_ramp_up_weeks} weeks")
            st.write(f"Remote-friendly: {'Yes' if m.remote_friendly else 'No'}")
            st.caption(m.why_it_fits)

    st.divider()
    left, right = st.columns([1, 1])

    with left:
        st.subheader("🧩 Skill Gap Analysis")
        st.write(f"Target role: **{result.skill_gap.role_title}**")
        st.write(f"Current overlap: **{result.skill_gap.overlap_pct}%**")
        if result.skill_gap.have_skills:
            st.write("✅ Skills you already have:")
            st.write(", ".join(result.skill_gap.have_skills))
        if result.skill_gap.missing_skills:
            st.write("📚 Skills to build (priority order):")
            for item in sorted(result.skill_gap.missing_skills, key=lambda x: x.priority):
                st.write(f"- **{item.skill}** ({item.priority} priority)")

    with right:
        st.subheader("📊 Employability Score")
        score = result.employability
        st.metric("Overall Score", f"{score.total_score}/100", score.band)

        b = score.breakdown.model_dump()
        fig = go.Figure(go.Bar(
            x=list(b.values()),
            y=[k.replace("_", " ").title() for k in b.keys()],
            orientation="h",
        ))
        fig.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10), xaxis_range=[0, 100])
        st.plotly_chart(fig, use_container_width=True)
        st.caption(score.explanation)

    st.divider()
    st.subheader("🗺️ Learning Roadmap")
    tabs = st.tabs([p.period for p in result.roadmap.plans])
    for tab, plan in zip(tabs, result.roadmap.plans):
        with tab:
            st.markdown(f"**Focus:** {plan.focus}")
            st.write("**Goals:**")
            for g in plan.goals:
                st.write(f"- {g}")
            st.write("**Milestones:**")
            for m in plan.milestones:
                st.write(f"- {m}")

    st.divider()
    st.subheader("✅ Next Steps")
    for step in result.next_steps:
        st.write(f"- {step}")
