"""
Adaptive Decision Engine.
Calculates fit across multiple dimensions using Local Semantic Evidence matching.
"""
from typing import Dict, Any, Tuple, List
import numpy as np

def calculate_fit(
    jd_reqs: Dict[str, Any], 
    evidence: Dict[str, Any], 
    base_confidence: float,
    semantic_score: float,
    req_similarities: np.ndarray = None,
    cand_evidence_idx: List[int] = None,
    evidence_metadata: List[Dict[str, Any]] = None
) -> Tuple[float, Dict[str, Any], List[Dict[str, Any]]]:
    """
    Computes the final score based on Dynamic Weights and Evidence Quality.
    Returns: (final_score, fit_dimensions, requirement_matrix)
    """
    must_haves = jd_reqs.get("must_haves", [])
    weights = jd_reqs.get("importance_weights", {})
    
    career_evidence = evidence.get("career_evidence", {})
    
    # 1. Technical Fit
    tech_score = 0.0
    req_matrix = []
    
    for i, req in enumerate(must_haves):
        best_sim = 0.0
        best_project = None
        
        # Local Semantic Match
        if req_similarities is not None and cand_evidence_idx:
            # req_similarities shape: [Num_Reqs, Total_Evidence]
            # Extract only this candidate's evidence scores for this requirement
            cand_sims = req_similarities[i, cand_evidence_idx]
            
            if len(cand_sims) > 0:
                local_best_idx = np.argmax(cand_sims)
                best_sim = float(cand_sims[local_best_idx])
                best_project = evidence_metadata[cand_evidence_idx[local_best_idx]]
                
        # Lower threshold slightly since MiniLM can be conservative for short strings
        if best_sim > 0.45:  
            # Base points for semantic match
            quality = 1.0 + best_sim 
            max_pts = 100.0 / max(1, len(must_haves))
            
            # The higher the similarity, the more points they get
            pts = min(max_pts, (best_sim * quality * 25.0))
            tech_score += pts
            
            title = best_project["title"] if best_project else "Unknown"
            ev_type = best_project["type"].title() if best_project else "Evidence"
            
            # Truncate title if it's too long
            if len(title) > 30:
                title = title[:27] + "..."
            
            req_matrix.append({
                "Requirement": req.title(),
                "Evidence": f"{ev_type}: '{title}'",
                "Similarity": f"{best_sim:.2f}",
                "Status": "[PASS]"
            })
        else:
            req_matrix.append({
                "Requirement": req.title(),
                "Evidence": "None found",
                "Similarity": f"{best_sim:.2f}",
                "Status": "[WARN]"
            })
            
    # Add overall semantic bonus
    tech_score = min(100.0, tech_score + (semantic_score * 2.5))
    
    # 2. Delivery Fit (Longevity, Promotion)
    delivery_score = 50.0 # Base assumption
    avg_tenure = career_evidence.get("avg_tenure_months", 0)
    if avg_tenure > 36: delivery_score += 30
    elif avg_tenure > 18: delivery_score += 15
    if career_evidence.get("promotions_in_company", False): delivery_score += 20
    delivery_score = min(100.0, delivery_score)
    
    # 3. Leadership Fit
    leadership_score = 0.0
    if career_evidence.get("leadership_experience", False):
        leadership_score = 100.0
        
    # 4. Logistics Fit
    logistics = evidence.get("logistics", {})
    logistics_score = 100.0
    notice_period = logistics.get("notice_period_days")
    if notice_period and notice_period > 60:
        logistics_score -= 50
        
    # Final Score Calculation
    final_score = (
        (tech_score * weights.get("technical_fit", 0.45)) +
        (delivery_score * weights.get("delivery_fit", 0.30)) +
        (leadership_score * weights.get("leadership_fit", 0.10)) +
        (logistics_score * weights.get("logistics_fit", 0.15))
    )
    
    # Apply Confidence Multiplier
    final_score = final_score * base_confidence
    
    fits = {
        "Technical Fit": round(tech_score, 1),
        "Delivery Fit": round(delivery_score, 1),
        "Leadership Fit": round(leadership_score, 1),
        "Logistics Fit": round(logistics_score, 1)
    }
    
    return final_score, fits, req_matrix
