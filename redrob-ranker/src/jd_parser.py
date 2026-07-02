"""
Dynamic JD Parser.
Parses the JD text to build the Requirement Evidence Model.
Since we cannot use a heavy LLM online, this uses a fast local heuristic parser
to demonstrate dynamic requirement extraction.
"""
from typing import Dict, Any, List

def parse_jd(jd_text: str) -> Dict[str, Any]:
    """
    Parses the JD to extract:
    - Must-Have skills
    - Nice-to-Have skills
    - Dynamic scoring weights (Importance)
    """
    text = jd_text.lower()
    
    # 1. Extract Must-Haves
    must_haves = []
    if "python" in text: must_haves.append("python")
    if "retrieval" in text or "search" in text: must_haves.append("retrieval")
    if "embedding" in text or "vector" in text: must_haves.append("vector db")
    if "ranking" in text or "learning-to-rank" in text: must_haves.append("ranking")
        
    # 2. Extract Nice-to-Haves
    nice_to_haves = []
    if "lora" in text or "peft" in text: nice_to_haves.append("llm fine-tuning")
    if "nlp" in text: nice_to_haves.append("nlp")
    
    # 3. Dynamic Importance Weights
    # Start with a balanced baseline
    importance = {
        "technical_fit": 0.45,
        "delivery_fit": 0.30,
        "leadership_fit": 0.10,
        "logistics_fit": 0.15
    }
    
    # Adapt weights based on JD language
    if "lead" in text or "manage" in text or "senior" in text:
        importance["leadership_fit"] += 0.15
        importance["technical_fit"] -= 0.15
        
    if "production" in text or "scale" in text or "shipped" in text:
        importance["delivery_fit"] += 0.10
        importance["logistics_fit"] -= 0.10

    # Ensure weights sum to 1.0 (approx)
    total = sum(importance.values())
    importance = {k: round(v/total, 2) for k, v in importance.items()}
        
    return {
        "must_haves": must_haves,
        "nice_to_haves": nice_to_haves,
        "importance_weights": importance
    }
