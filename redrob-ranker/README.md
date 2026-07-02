# Redrob AI — Intelligent Candidate Discovery & Ranking

An AI-powered candidate ranking system that ranks candidates **the way a great recruiter would** — not by matching keywords, but by understanding who genuinely fits the role.

## Approach

### Why Not Just Keyword/Embedding Matching?

The JD itself warns: *"The right answer is NOT find candidates whose skills contain the most AI keywords. That's a trap we've explicitly built into the dataset."*

Our system uses a **multi-dimensional scoring architecture** that evaluates candidates across 5 independent dimensions:

| Dimension | Weight | What It Evaluates |
|---|---|---|
| **Career Trajectory** | 25/100 | Title relevance, product vs consulting experience, actual ML work in descriptions, job stability, career progression |
| **Skill Authenticity** | 25/100 | Core JD skill presence with depth, platform assessment validation, skill-title consistency, endorsement/duration cross-validation |
| **Semantic Match** | 20/100 | Sentence-transformer embedding similarity between candidate profile text and JD requirements |
| **Behavioral Availability** | 15/100 | Platform activity recency, recruiter responsiveness, interview completion rate, verification status |
| **Logistics Fit** | 15/100 | Location proximity, notice period, salary range, work mode preference, relocation willingness |

### Key Differentiators

1. **Honeypot Detection**: Identifies ~80 impossible profiles via date arithmetic, skill-duration inconsistencies, and logical impossibilities
2. **Keyword Stuffer Trap Avoidance**: Cross-validates skills against career titles and descriptions — a "Marketing Manager" with 10 AI skills gets penalized, not promoted
3. **Consulting Career Flag**: The JD explicitly disqualifies career-long IT consulting — we detect and down-weight
4. **Behavioral Signal Integration**: Uses all 23 Redrob platform signals as a hiring-feasibility multiplier
5. **Honest Reasoning**: Each candidate gets specific, fact-based reasoning referencing their actual profile

## Project Structure

```
redrob-ranker/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── submission_metadata.yaml   # Hackathon metadata
├── precompute.py              # Pre-computation pipeline (run once)
├── rank.py                    # Main ranking step (≤5 min, CPU)
├── src/
│   ├── __init__.py
│   ├── utils.py               # JD-derived constants & helpers
│   ├── honeypot_detector.py   # Honeypot identification
│   ├── career_scorer.py       # Career trajectory scoring
│   ├── skill_scorer.py        # Skill authenticity scoring
│   ├── semantic_scorer.py     # Embedding-based similarity
│   ├── behavioral_scorer.py   # Behavioral signal scoring
│   ├── logistics_scorer.py    # Location/notice/salary fit
│   └── reasoning_gen.py       # Per-candidate reasoning
└── data/                      # Pre-computed artifacts
    ├── features.parquet       # Extracted features (100K rows)
    ├── embeddings.npz         # Sentence-transformer embeddings
    ├── embedding_ids.json     # Candidate ID order
    └── candidate_index.json   # Raw candidate data reference
```

## Setup & Reproduction

### Prerequisites

- Python 3.10+
- 16 GB RAM (for embedding computation)
- No GPU required

### Installation

```bash
pip install -r requirements.txt
```

### Step 1: Pre-computation (runs once, ~20-30 min)

```bash
python precompute.py --candidates ./candidates.jsonl --out-dir ./data
```

This extracts features and computes sentence-transformer embeddings for all 100K candidates.

### Step 2: Ranking (≤5 min, CPU, no network)

```bash
python rank.py --candidates ./candidates.jsonl --out ./submission.csv
```

This loads pre-computed artifacts and produces the top-100 ranked CSV.

### Validation

```bash
python validate_submission.py submission.csv
```

## Compute Environment

- Platform: Windows 11
- CPU: Intel Core / AMD Ryzen (8+ cores)
- RAM: 16 GB
- Python: 3.11+
- GPU: Not used (CPU only)
- Network: Not used during ranking

## AI Tools Declaration

AI tools were used for code review, architecture discussion, and development assistance. All engineering decisions, scoring logic, and candidate evaluation criteria are original work based on deep analysis of the JD and dataset.

## License

MIT
