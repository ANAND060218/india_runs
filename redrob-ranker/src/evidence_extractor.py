"""
Evidence Extractor — offline candidate extraction.
Builds the Candidate Evidence Model from raw profile data.
"""
from typing import Dict, Any
import datetime

def build_evidence_model(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract structured evidence from candidate data.
    Builds a rich JSON representation of verifiable skills, career trajectory, and behavior.
    """
    evidence = {
        "candidate_id": candidate.get("candidate_id"),
        "skills": {},
        "career_evidence": {},
        "logistics_evidence": {},
        "behavioral_evidence": {}
    }

    # 1. Skill Evidence
    skills = candidate.get("skills", [])
    assessments = candidate.get("redrob_signals", {}).get("skill_assessment_scores", {})
    career = candidate.get("career_history", [])
    
    for skill in skills:
        name = skill.get("name", "")
        if not name:
            continue
            
        name_lower = name.lower()
        evidence_count = 0
        production_usage = False
        recency = 9999 # months since used
        
        # Check career history for evidence
        for job in career:
            desc = job.get("description", "").lower()
            title = job.get("title", "").lower()
            if name_lower in desc or name_lower in title:
                evidence_count += 1
                production_usage = True
                
                # estimate recency
                is_current = job.get("is_current", False)
                if is_current:
                    recency = 0
                else:
                    # just a heuristic, assume 12 months for non-current but matched jobs
                    recency = min(recency, 12)
        
        # Adjust for endorsements and duration
        duration_months = skill.get("duration_months", 0)
        endorsements = skill.get("endorsements", 0)
        if endorsements > 10:
            evidence_count += 1
            
        assessment_score = assessments.get(name, None)
        if assessment_score:
            evidence_count += 1
            
        evidence["skills"][name] = {
            "name": name,
            "evidence_count": evidence_count,
            "duration_months": duration_months,
            "production_usage": production_usage,
            "assessment_score": assessment_score,
            "recency_months": recency if recency != 9999 else None,
            "proficiency": skill.get("proficiency", "beginner")
        }

    # 2. Career Evidence
    ml_keywords = ["machine learning", "ml", "ai", "artificial intelligence", "data science", "deep learning", "nlp", "llm", "engineer"]
    ml_roles = 0
    total_ml_duration = 0
    
    for job in career:
        text = f"{job.get('title', '')} {job.get('description', '')}".lower()
        if any(k in text for k in ml_keywords):
            ml_roles += 1
            total_ml_duration += job.get("duration_months", 0)
            
    evidence["career_evidence"] = {
        "ml_roles_count": ml_roles,
        "total_ml_duration_months": total_ml_duration,
        "total_experience_years": candidate.get("profile", {}).get("years_of_experience", 0),
        "career_length_months": sum(j.get("duration_months", 0) for j in career)
    }
    
    # 3. Logistics
    signals = candidate.get("redrob_signals", {})
    evidence["logistics_evidence"] = {
        "notice_period_days": signals.get("notice_period_days", 90),
        "location": candidate.get("profile", {}).get("location", ""),
        "country": candidate.get("profile", {}).get("country", ""),
        "willing_to_relocate": signals.get("willing_to_relocate", False)
    }
    
    # 4. Behavioral
    last_active = signals.get("last_active_date", "")
    days_inactive = 9999
    if last_active:
        try:
            date = datetime.datetime.strptime(last_active, "%Y-%m-%d")
            # Using roughly current time
            now = datetime.datetime(2026, 6, 26) 
            days_inactive = (now - date).days
        except Exception:
            pass
            
    evidence["behavioral_evidence"] = {
        "days_inactive": max(0, days_inactive),
        "recruiter_response_rate": signals.get("recruiter_response_rate", 0.0),
        "profile_completeness_score": signals.get("profile_completeness_score", 0.0)
    }

    return evidence
