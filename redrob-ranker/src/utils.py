"""
Common constants, utilities, and the structured JD representation.

This module defines the "ground truth" understanding of the job description
so every scorer module references a single source of truth.
"""

import re
from datetime import datetime, date
from typing import List, Dict, Any, Optional

# ---------------------------------------------------------------------------
# JD-derived constants
# ---------------------------------------------------------------------------

# Core required skills (from "Things you absolutely need" in the JD)
CORE_REQUIRED_SKILLS = {
    # Embeddings & retrieval
    "embeddings", "sentence-transformers", "sentence transformers",
    "openai embeddings", "bge", "e5", "retrieval", "information retrieval",
    "semantic search", "dense retrieval",
    # Vector DBs / hybrid search
    "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch",
    "faiss", "vector database", "vector db", "hybrid search",
    # Python
    "python",
    # Ranking & evaluation
    "ranking", "search ranking", "learning to rank", "ltr",
    "ndcg", "mrr", "map", "a/b testing", "evaluation",
    # NLP / IR
    "nlp", "natural language processing", "information retrieval",
    "text mining", "transformers", "bert", "huggingface",
}

# Nice-to-have skills (from JD)
NICE_TO_HAVE_SKILLS = {
    "lora", "qlora", "peft", "fine-tuning", "fine tuning", "finetuning",
    "llm fine-tuning", "fine-tuning llms",
    "xgboost", "lightgbm", "learning to rank",
    "hr-tech", "recruiting", "marketplace",
    "distributed systems", "inference optimization",
    "open source", "open-source",
}

# AI / ML broad skill keywords (for detecting keyword stuffers)
AI_ML_SKILL_KEYWORDS = {
    "machine learning", "deep learning", "neural network", "neural networks",
    "tensorflow", "pytorch", "keras", "scikit-learn", "sklearn",
    "nlp", "natural language processing", "computer vision",
    "reinforcement learning", "gans", "generative ai",
    "transformer", "transformers", "bert", "gpt",
    "llm", "large language model", "rag",
    "embeddings", "vector", "fine-tuning", "fine tuning",
    "mlops", "model deployment", "model serving",
    "recommendation system", "search", "ranking",
    "data science", "feature engineering", "model training",
    "huggingface", "langchain", "openai",
    "object detection", "image classification", "speech recognition",
    "tts", "bentoml", "milvus", "pinecone", "faiss",
    "weights & biases", "wandb", "mlflow",
    "lora", "qlora", "peft", "rlhf",
    "statistical modeling", "bayesian",
    "spark", "hadoop", "airflow", "kafka",
    "python", "sql",
}

# Relevant title keywords for AI/ML engineering roles
RELEVANT_TITLE_KEYWORDS = [
    "ml engineer", "machine learning engineer",
    "ai engineer", "artificial intelligence engineer",
    "data scientist", "senior data scientist",
    "research engineer", "applied scientist",
    "nlp engineer", "search engineer",
    "ranking engineer", "recommendation engineer",
    "deep learning engineer", "software engineer",
    "backend engineer", "data engineer",
    "senior engineer", "staff engineer",
    "principal engineer", "tech lead",
    "full stack", "fullstack",
]

# Non-relevant titles (red flags when combined with AI skills)
NON_RELEVANT_TITLES = [
    "marketing manager", "hr manager", "human resources",
    "accountant", "accounting", "finance manager",
    "sales executive", "sales manager", "business development",
    "customer support", "customer service", "customer success",
    "operations manager", "operations lead",
    "content writer", "copywriter", "content manager",
    "graphic designer", "ui designer", "ux designer",
    "civil engineer", "mechanical engineer", "electrical engineer",
    "chemical engineer",
    "project manager", "program manager", "scrum master",
    "product manager",  # debatable, but JD wants IC engineers
    "teacher", "professor", "lecturer",
]

# Major consulting / IT services companies (JD explicitly flags these)
CONSULTING_COMPANIES = {
    "tcs", "tata consultancy services",
    "infosys",
    "wipro",
    "accenture",
    "cognizant",
    "capgemini",
    "hcl", "hcl technologies",
    "tech mahindra",
    "mindtree",
    "mphasis",
    "ltimindtree",
    "lti",
    "hexaware",
    "birlasoft",
    "zensar",
    "cyient",
    "persistent systems",
    "coforge", "niit technologies",
    "larsen & toubro infotech",
    "l&t infotech",
}

# Target locations (from JD)
TARGET_CITIES_INDIA = {
    "pune", "noida", "hyderabad", "mumbai", "delhi",
    "delhi ncr", "new delhi", "gurgaon", "gurugram",
    "bangalore", "bengaluru", "chennai", "kolkata",
}

PREFERRED_CITIES = {"pune", "noida"}

# Reference date for recency calculations
REFERENCE_DATE = date(2026, 6, 1)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def normalize_text(text: str) -> str:
    """Lowercase and strip a string for comparison."""
    if not text:
        return ""
    return text.strip().lower()


def parse_date_safe(date_str: Optional[str]) -> Optional[date]:
    """Parse a date string safely, returning None on failure."""
    if not date_str:
        return None
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def days_since(d: Optional[date], reference: date = REFERENCE_DATE) -> int:
    """Return the number of days between a date and the reference date."""
    if d is None:
        return 9999  # treat missing as very old
    delta = reference - d
    return max(0, delta.days)


def skill_name_matches(skill_name: str, keyword_set: set) -> bool:
    """Check if a skill name matches any keyword in the set (case-insensitive)."""
    name_lower = normalize_text(skill_name)
    if name_lower in keyword_set:
        return True
    # Check for partial matches (e.g., "fine-tuning llms" contains "fine-tuning")
    for kw in keyword_set:
        if kw in name_lower or name_lower in kw:
            return True
    return False


def is_consulting_company(company_name: str) -> bool:
    """Check if a company is a major IT consulting firm."""
    name_lower = normalize_text(company_name)
    for consulting in CONSULTING_COMPANIES:
        if consulting in name_lower or name_lower in consulting:
            return True
    return False


def title_is_relevant(title: str) -> bool:
    """Check if a job title is relevant to the AI engineer role."""
    title_lower = normalize_text(title)
    for kw in RELEVANT_TITLE_KEYWORDS:
        if kw in title_lower:
            return True
    return False


def title_is_non_relevant(title: str) -> bool:
    """Check if a job title is clearly non-relevant."""
    title_lower = normalize_text(title)
    for kw in NON_RELEVANT_TITLES:
        if kw in title_lower:
            return True
    return False
