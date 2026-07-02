"""
Semantic Scorer — embedding-based similarity between candidate profiles and JD.

Uses pre-computed embeddings from sentence-transformers to compute cosine
similarity. This is intentionally one signal among many (0-20 points) rather
than the dominant signal, because the JD warns against pure keyword/embedding
matching.

The embedding text for each candidate is constructed from:
  - summary
  - concatenated career history descriptions
  - skill names (weighted by proficiency)
"""

import numpy as np
from typing import Dict, Any, Tuple, Optional


# The JD text to embed — extracted key requirements only, not the full prose
JD_EMBEDDING_TEXT = """
Senior AI Engineer at an AI-native talent intelligence platform.
Building ranking, retrieval, and matching systems for recruiter search.
Production experience with embeddings-based retrieval systems, sentence-transformers,
vector databases, hybrid search, Pinecone, Weaviate, Qdrant, Milvus, FAISS.
Strong Python. Evaluation frameworks for ranking systems: NDCG, MRR, MAP, A/B testing.
LLM fine-tuning, LoRA, PEFT. Learning-to-rank models. NLP and information retrieval.
Shipped end-to-end ranking, search, or recommendation system to real users at scale.
Product company experience, not pure consulting. 5-9 years experience.
Located in India, Pune or Noida preferred. Hybrid work mode.
"""


def build_candidate_text(candidate: Dict[str, Any]) -> str:
    """
    Build the text representation of a candidate for embedding.

    Combines summary, career descriptions, and top skills into a single
    string optimized for semantic similarity comparison.
    """
    parts = []

    # Profile summary
    profile = candidate.get("profile", {})
    headline = profile.get("headline", "")
    summary = profile.get("summary", "")
    current_title = profile.get("current_title", "")

    if headline:
        parts.append(headline)
    if current_title:
        parts.append(f"Current role: {current_title}")
    if summary:
        parts.append(summary)

    # Career descriptions (most informative signal)
    career = candidate.get("career_history", [])
    for job in career:
        title = job.get("title", "")
        desc = job.get("description", "")
        if desc:
            parts.append(f"{title}: {desc}")

    # Skills (name + proficiency)
    skills = candidate.get("skills", [])
    skill_parts = []
    for skill in skills:
        name = skill.get("name", "")
        prof = skill.get("proficiency", "")
        if name:
            skill_parts.append(f"{name} ({prof})")

    if skill_parts:
        parts.append("Skills: " + ", ".join(skill_parts))

    return " ".join(parts)


def compute_semantic_score(
    candidate_embedding: np.ndarray,
    jd_embedding: np.ndarray,
    max_score: float = 20.0,
) -> Tuple[float, Dict[str, Any]]:
    """
    Compute semantic similarity score between a candidate and the JD.

    Uses cosine similarity, then maps to 0-max_score range.
    Cosine similarity typically ranges 0.0 to 1.0 for positive embeddings,
    but we use a nonlinear mapping to spread out the top candidates.

    Returns:
        (score: float 0-20, details: dict)
    """
    # Cosine similarity
    norm_c = np.linalg.norm(candidate_embedding)
    norm_j = np.linalg.norm(jd_embedding)

    if norm_c == 0 or norm_j == 0:
        return 0.0, {"cosine_sim": 0.0}

    cosine_sim = float(np.dot(candidate_embedding, jd_embedding) / (norm_c * norm_j))

    # Map cosine similarity to score
    # Typical range for meaningful candidates: 0.2 - 0.7
    # We use a piecewise linear mapping:
    #   < 0.15 → 0
    #   0.15 - 0.30 → 0 to 5
    #   0.30 - 0.45 → 5 to 12
    #   0.45 - 0.60 → 12 to 17
    #   > 0.60 → 17 to 20

    if cosine_sim < 0.15:
        score = 0.0
    elif cosine_sim < 0.30:
        score = ((cosine_sim - 0.15) / 0.15) * 5.0
    elif cosine_sim < 0.45:
        score = 5.0 + ((cosine_sim - 0.30) / 0.15) * 7.0
    elif cosine_sim < 0.60:
        score = 12.0 + ((cosine_sim - 0.45) / 0.15) * 5.0
    else:
        score = 17.0 + min(3.0, ((cosine_sim - 0.60) / 0.20) * 3.0)

    score = max(0.0, min(max_score, score))

    return round(score, 2), {"cosine_sim": round(cosine_sim, 4)}
