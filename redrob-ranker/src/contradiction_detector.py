"""
Contradiction & Missing Evidence Detector.
Evaluates the Candidate Evidence Model for logical inconsistencies and missing proof.
"""
from typing import Dict, Any, Tuple, List

def evaluate_confidence(candidate: Dict[str, Any], evidence: Dict[str, Any]) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Calculate confidence based on source consistency, timeline consistency, and missing evidence.
    Returns: (confidence_score [0.0 - 1.0], list of penalties)
    """
    penalties = []
    base_confidence = 0.95
    
    profile = candidate.get("profile", {})
    yoe = profile.get("years_of_experience", 0.0)
    career_evidence = evidence.get("career_evidence", {})
    career_months = career_evidence.get("career_length_months", 0)
    
    # 1. Timeline Contradiction (Critical)
    # Claiming 10 years of experience but only having 2 years in career history
    calculated_yoe = career_months / 12.0
    if yoe > (calculated_yoe + 3.0):
        penalties.append({"type": "Critical", "reason": f"Claims {yoe} YOE but timeline only shows {calculated_yoe:.1f} years."})
        base_confidence -= 0.40
        
    # 2. Missing Evidence for Advanced Skills (Major/Minor)
    skills_evidence = evidence.get("skills", {})
    for skill_name, details in skills_evidence.items():
        proficiency = details.get("proficiency", "beginner")
        evidence_count = details.get("evidence_count", 0)
        
        if proficiency == "advanced" and evidence_count == 0:
            penalties.append({"type": "Major", "reason": f"Claims 'advanced' in {skill_name} but zero evidence in career or assessments."})
            base_confidence -= 0.15
        elif proficiency == "intermediate" and evidence_count == 0:
            penalties.append({"type": "Minor", "reason": f"Claims 'intermediate' in {skill_name} with no evidence."})
            base_confidence -= 0.05
            
    # 3. Completeness (Minor)
    completeness = evidence.get("behavioral_evidence", {}).get("profile_completeness_score", 100)
    if completeness < 50:
        penalties.append({"type": "Minor", "reason": f"Low profile completeness ({completeness}%)."})
        base_confidence -= 0.05
        
    # Clamp confidence
    final_confidence = max(0.10, min(1.0, base_confidence))
    
    return round(final_confidence, 2), penalties
