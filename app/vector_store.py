"""
Vector Store -- real semantic retrieval over the Career KB, using Chroma.

EMBEDDING BACKEND
-----------------
Default: TF-IDF (scikit-learn), fit once on the KB corpus and persisted
alongside the Chroma collection. This is deliberately lightweight:
- Zero downloads, zero API cost, runs fully offline
- For a KB of ~15-50 roles, TF-IDF cosine similarity captures the same
  signal a full embedding model would (shared vocabulary: "stakeholder
  management", "remote", "HR", etc. is exactly what differentiates roles)

Optional upgrade: set EMBEDDING_BACKEND=sentence-transformers in .env to
use real dense embeddings (all-MiniLM-L6-v2) once your KB grows past the
point where word-overlap stops being a good enough signal (roughly 100+
roles, or descriptions that don't share vocabulary). Falls back to TF-IDF
automatically if the model can't be downloaded or the package isn't
installed -- the system never hard-fails because of this choice.

Why Chroma at all, then, if TF-IDF doesn't need a vector DB?
Because the *storage and query interface* is what should be standard,
not the embedding model. Swapping TF-IDF for real embeddings later means
changing one function, not re-architecting retrieval.
"""
from __future__ import annotations
import os
import pickle
from pathlib import Path
from typing import List, Tuple

import chromadb
from chromadb import EmbeddingFunction, Documents, Embeddings
from sklearn.feature_extraction.text import TfidfVectorizer

from app.kb_loader import load_roles

STORE_DIR = Path(__file__).parent / "kb" / "_vector_store"
VECTORIZER_PATH = STORE_DIR / "tfidf_vectorizer.pkl"
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "tfidf")  # "tfidf" | "sentence-transformers"


def _role_corpus_text(role: dict) -> str:
    return " ".join([
        role["title"],
        role["description"],
        " ".join(role["required_skills"]),
        " ".join(role.get("transferable_from", [])),
        role["category"],
    ])


class TfidfEmbeddingFunction(EmbeddingFunction):
    """Fit-once TF-IDF vectorizer wrapped as a Chroma embedding function."""

    def __init__(self, corpus: List[str] | None = None):
        STORE_DIR.mkdir(parents=True, exist_ok=True)
        if VECTORIZER_PATH.exists() and corpus is None:
            with open(VECTORIZER_PATH, "rb") as f:
                self.vectorizer: TfidfVectorizer = pickle.load(f)
        else:
            self.vectorizer = TfidfVectorizer(stop_words="english", max_features=2048)
            self.vectorizer.fit(corpus)
            with open(VECTORIZER_PATH, "wb") as f:
                pickle.dump(self.vectorizer, f)

    def __call__(self, input: Documents) -> Embeddings:
        matrix = self.vectorizer.transform(input)
        return matrix.toarray().tolist()

    @staticmethod
    def name() -> str:
        return "tfidf_career_kb"


def _try_sentence_transformer_embedder():
    """Best-effort load of a real embedding model. Returns None on any
    failure (no internet, package missing, etc.) so callers can fall back
    to TF-IDF without crashing."""
    try:
        from chromadb.utils import embedding_functions
        return embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    except Exception as e:
        print(f"[vector_store] sentence-transformers backend unavailable ({e}); using TF-IDF.")
        return None


def get_embedding_function():
    if EMBEDDING_BACKEND == "sentence-transformers":
        embedder = _try_sentence_transformer_embedder()
        if embedder is not None:
            return embedder
    roles = load_roles()
    corpus = [_role_corpus_text(r) for r in roles]
    return TfidfEmbeddingFunction(corpus=corpus)


_collection = None


def get_collection():
    """Builds (once) and returns the Chroma collection for the Career KB."""
    global _collection
    if _collection is not None:
        return _collection

    client = chromadb.PersistentClient(path=str(STORE_DIR))
    embed_fn = get_embedding_function()

    try:
        client.delete_collection("career_roles")
    except Exception:
        pass

    collection = client.create_collection("career_roles", embedding_function=embed_fn)
    roles = load_roles()
    collection.add(
        ids=[r["id"] for r in roles],
        documents=[_role_corpus_text(r) for r in roles],
        metadatas=[{"title": r["title"], "category": r["category"]} for r in roles],
    )
    _collection = collection
    return collection


def semantic_match(profile_text: str, top_k: int = 5) -> List[Tuple[str, float]]:
    """
    Returns [(role_id, similarity_score_0_to_100), ...] ranked by semantic
    similarity between the user's profile text and each role's KB entry.
    """
    collection = get_collection()
    n_results = min(top_k, collection.count()) or 1
    results = collection.query(query_texts=[profile_text], n_results=n_results)

    ids = results["ids"][0]
    distances = results["distances"][0]  # Chroma default: squared L2 (lower = closer)

    if not distances:
        return []
    max_dist = max(distances) or 1.0
    scores = [round(100 * (1 - (d / max_dist)), 1) for d in distances]
    return list(zip(ids, scores))
