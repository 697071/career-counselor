# SheStarts AI Career Counselor

An AI-powered career counselor for women restarting their careers after a
break — built as a grounded, explainable multi-agent pipeline rather than a
single freeform LLM prompt.

## Quickstart

```bash
python3 -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt
cp .env.example .env             # defaults to MOCK_LLM=true — runs free, offline, no API key
streamlit run streamlit_app.py
```

Open the URL Streamlit prints (usually http://localhost:8501), click
**"Load sample user"** in the sidebar to try the exact persona from the
assignment brief, and hit **"Get my career assessment."**

To also run the API layer:
```bash
uvicorn app.main:app --reload
# docs at http://127.0.0.1:8000/docs
```

### Using a real LLM
Set `MOCK_LLM=false` and add a free `OPENROUTER_API_KEY` from
https://openrouter.ai in `.env`. Everything else stays the same — the
mock and live paths share the exact same agents and graph.

## Architecture

```
User input (free text)
   │
   ▼
┌─────────────┐
│  Profiler   │  free text → structured UserProfile (Pydantic-validated)
└─────────────┘
   │
   ▼
┌─────────────┐      ┌──────────────────────┐
│   Matcher   │◄────►│ Chroma Vector Store   │  semantic similarity over
└─────────────┘      │ (TF-IDF embeddings,   │  role descriptions/skills,
   │                 │  zero-cost, local)    │  blended with exact overlap
   │                 └──────────────────────┘
   ▼                     (LLM only writes the "why it fits" sentence —
┌─────────────┐           ranking itself is computed, not generated)
│ Skill Gap   │  have vs missing skills for the chosen role, priority-tagged
└─────────────┘
   │
   ▼
┌─────────────┐
│  Roadmap    │  30/60/90-day plan, sequenced by skill priority
└─────────────┘
   │
   ▼
┌─────────────┐
│   Scorer    │  deterministic Employability Score (NOT an LLM call)
└─────────────┘
   │
   ▼
  Final result (top matches, skill gap, roadmap, score, next steps)
```

Every node is optionally traced via LangSmith (free tier) when
`LANGCHAIN_TRACING_V2=true` — see "Tracing & Evals" below.

Orchestrated with **LangGraph** as an explicit state graph (see
`app/graph.py`) rather than a single chained prompt — each node has one
job and a typed input/output, so the system's reasoning is traceable.

### Vector store: why TF-IDF by default, not sentence-transformers
The Matcher blends two signals: exact skill overlap (65% weight) and
semantic similarity from a **real Chroma vector store** (35% weight) —
this is genuine retrieval-augmented matching, not string matching dressed
up. The embedding function is TF-IDF by default rather than a downloaded
neural model, for a deliberate reason: at ~15 KB roles, TF-IDF cosine
similarity captures the same signal a dense embedding model would (shared
vocabulary IS the differentiating signal between roles), with zero
download, zero cost, and zero risk of failing in a network-restricted
environment.

Swap to real dense embeddings the moment the KB grows past the point
where word-overlap stops being enough — set
`EMBEDDING_BACKEND=sentence-transformers` in `.env`. It downloads
`all-MiniLM-L6-v2` once (~80MB, free, no API key) and the rest of the
pipeline is unchanged. If the model can't be downloaded for any reason,
it automatically falls back to TF-IDF rather than crashing.

### Tracing & Evals
- **Tracing**: optional, free-tier LangSmith (`app/tracing.py`). Disabled
  by default — every agent node is wrapped in a no-op decorator unless
  `LANGCHAIN_API_KEY` is set, so this costs nothing until you opt in.
  When enabled, every Profiler/Matcher/SkillGap/Roadmap/Scorer call shows
  up as a trace at smith.langchain.com — useful screenshots for the
  architecture doc and demo video.
- **Evals**: `tests/test_eval.py` — 4 representative user profiles with
  expected employability-band ranges, run automatically with `pytest`.
  This is what actually demonstrates "AI/ML Thinking": the deterministic
  parts of the pipeline (scoring, roadmap sequencing) are tested against
  expected behavior, not just shipped on faith. Run with:
  ```bash
  pytest tests/test_eval.py -v
  ```


### Why grounded, not freeform
The Matcher only ranks roles from a curated **Career KB**
(`app/kb/roles.json`, 15 roles with required skills, ramp-up time, remote-
friendliness, and which backgrounds transfer in). The LLM never invents a
role or its requirements — it only explains a match that was already
computed from data. This is what makes the recommendations explainable
and reproducible instead of plausible-sounding guesses.

### Employability Scoring Framework
A weighted 0–100 score, computed in plain Python (`app/scoring.py`), not
by an LLM — so the same input always produces the same score and every
component is independently explainable:

| Factor | Weight |
|---|---|
| Skill match | 30% |
| Goal-timeline realism | 20% |
| Time investment | 15% |
| Career-gap recency | 15% |
| Market accessibility | 10% |
| Confidence/readiness self-report | 10% |

Scores bucket into bands: **Ready Now** (75+) / **Ready Soon** (55–74) /
**Needs Foundation** (35–54) / **Needs Significant Prep** (<35). The LLM
narrates the breakdown afterward; it never sets the number.

## Project structure

```
career-counselor/
├── app/
│   ├── agents/
│   │   ├── profiler.py      # free text -> UserProfile
│   │   ├── matcher.py       # profile -> ranked role matches (overlap + semantic)
│   │   ├── skill_gap.py     # role -> have/missing skills
│   │   └── roadmap.py       # gap -> 30/60/90 day plan
│   ├── kb/roles.json        # career knowledge base (grounding data)
│   ├── kb_loader.py         # KB loading + exact skill overlap/synonym matching
│   ├── vector_store.py      # Chroma vector store + TF-IDF embedding function
│   ├── scoring.py           # deterministic employability scorer
│   ├── tracing.py           # optional free-tier LangSmith tracing (no-op by default)
│   ├── llm.py               # OpenRouter client + mock-mode fallback
│   ├── models.py            # Pydantic schemas shared across the pipeline
│   ├── graph.py             # LangGraph pipeline wiring
│   └── main.py               # FastAPI app
├── tests/
│   └── test_eval.py         # eval set: 4 profiles + deterministic-scoring checks
├── streamlit_app.py          # demo UI
├── requirements.txt
└── .env.example
```

## Free-by-default, end to end
Every piece of this stack runs at zero cost with no API key required:
- **MOCK_LLM=true** (default) — pipeline runs fully offline with realistic
  canned responses; flip to `false` + add a free OpenRouter key (free-tier
  model slugs already set in `.env.example`) for live LLM calls
- **Chroma + TF-IDF embeddings** — real vector DB, zero downloads, zero cost
- **LangSmith tracing** — free tier, opt-in, no-op until you add a key
- **pytest eval set** — local, free, no external calls

## Known limitations / next steps
- KB is static (15 roles) — production version would pull from a live
  labor-market API and use embeddings for semantic skill matching at scale.
- Skill extraction in mock mode is rule-based; live mode relies on the LLM's
  JSON extraction, validated against the Pydantic schema as a safety net.
- No persistence yet — each session is stateless; a real product would
  store profiles/progress to track the 30/60/90 plan over time.
