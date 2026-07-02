#!/usr/bin/env python3
"""
Main Ranking Pipeline — Evidence-Centric Hiring Intelligence.

Runs ONLINE (≤ 5 mins). 
1. Reads and parses JD dynamically.
2. Loads pre-computed Evidence Networks and Embeddings.
3. Computes Adaptive Score and Confidence using Local Semantic Search.
4. Generates Output with Requirement Satisfaction Matrix.

Usage:
    python rank.py --candidates ./candidates.jsonl --out ./submission.csv
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from src.jd_parser import parse_jd
from src.adaptive_scorer import calculate_fit
from src.semantic_scorer import compute_semantic_score, JD_EMBEDDING_TEXT

def load_precomputed(data_dir: str):
    """Load pre-computed evidence and embeddings."""
    data_path = Path(data_dir)
    evidence_path = data_path / "evidence.parquet"
    embeddings_path = data_path / "embeddings.npz"
    ids_path = data_path / "embedding_ids.json"
    metadata_path = data_path / "evidence_metadata.json"

    evidence_df = None
    embeddings = None
    jd_embedding = None
    embedding_ids = None
    evidence_embeddings = None
    evidence_metadata = None

    if evidence_path.exists():
        print(f"Loading evidence from {evidence_path}...")
        evidence_df = pd.read_parquet(evidence_path)

    if embeddings_path.exists() and ids_path.exists():
        print(f"Loading embeddings from {embeddings_path}...")
        data = np.load(embeddings_path)
        embeddings = data["candidate_embeddings"]
        jd_embedding = data["jd_embedding"]
        if "evidence_embeddings" in data:
            evidence_embeddings = data["evidence_embeddings"]
        with open(ids_path, "r", encoding="utf-8") as f:
            embedding_ids = json.load(f)
            
    if metadata_path.exists():
        print(f"Loading evidence metadata from {metadata_path}...")
        with open(metadata_path, "r", encoding="utf-8") as f:
            evidence_metadata = json.load(f)

    return evidence_df, embeddings, jd_embedding, embedding_ids, evidence_embeddings, evidence_metadata


def rank_candidates(
    evidence_df: pd.DataFrame,
    embeddings: np.ndarray,
    jd_embedding: np.ndarray,
    embedding_ids: list,
    evidence_embeddings: np.ndarray,
    evidence_metadata: list,
    jd_text: str,
    top_n: int = 100
) -> list:
    """
    Perform adaptive matching between JD requirements and Candidate Evidence
    using a localized Semantic Search engine.
    """
    print("\n=== Adaptive Matching Pipeline ===")
    
    # Parse JD
    print("Parsing Job Description dynamically...")
    jd_reqs = parse_jd(jd_text)
    must_haves = jd_reqs["must_haves"]
    print(f"  Must-Haves: {must_haves}")
    print(f"  Weights: {jd_reqs['importance_weights']}")
    
    # Group evidence indices by candidate
    cand_evidence_idx = {}
    if evidence_metadata:
        print("Indexing candidate local evidence...")
        for idx, meta in enumerate(evidence_metadata):
            cid = meta["cid"]
            if cid not in cand_evidence_idx:
                cand_evidence_idx[cid] = []
            cand_evidence_idx[cid].append(idx)
            
    # Compute Must-Have similarities globally
    req_similarities = None
    if must_haves and evidence_embeddings is not None:
        print("Embedding JD Requirements...")
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer("all-MiniLM-L6-v2")
        must_haves_emb = model.encode(must_haves, normalize_embeddings=True)
        
        print("Executing Global Vector Search...")
        # Dot product gives Cosine Similarity because embeddings are normalized
        req_similarities = np.dot(must_haves_emb, evidence_embeddings.T)
    
    valid_ids = evidence_df.index.tolist()
    id_to_idx = {cid: i for i, cid in enumerate(embedding_ids)} if embedding_ids else {}
    
    results_data = []

    for cid in tqdm(valid_ids, desc="Scoring Candidates"):
        row = evidence_df.loc[cid]
        evidence = json.loads(row["evidence_json"])
        base_confidence = float(row["confidence"])
        penalties = json.loads(row["penalties_json"])
        
        # Semantic Score
        sem_score = 0.0
        if embeddings is not None and cid in id_to_idx:
            idx = id_to_idx[cid]
            sem_score, _ = compute_semantic_score(embeddings[idx], jd_embedding)
            
        # Calculate Fit with Local Semantic Matcher
        final_score, fits, req_matrix = calculate_fit(
            jd_reqs, evidence, base_confidence, sem_score,
            req_similarities, cand_evidence_idx.get(cid, []), evidence_metadata
        )
        
        # Build Natural Language Explanation String
        passed_reqs = []
        failed_reqs = []
        for r in req_matrix:
            if r['Status'] == '[PASS]':
                # Strip prefix for cleaner reading
                evidence = str(r['Evidence']).replace('Project: ', '').replace('Skill: ', '').strip("'")
                passed_reqs.append(f"{r['Requirement']} (via {evidence})")
            else:
                failed_reqs.append(r['Requirement'])
        
        reasoning = f"Solid fit with {fits['Technical Fit']:.0f}% technical alignment and {int(base_confidence*100)}% confidence. "
        
        if passed_reqs:
            reasoning += f"Demonstrates proven background in {', '.join(passed_reqs)}. "
        if failed_reqs:
            reasoning += f"However, shows potential gaps in {', '.join(failed_reqs)}. "
            
        if penalties:
            criticals = [p['reason'] for p in penalties if p['type'] == 'Critical']
            if criticals:
                reasoning += f"Critical flag: {criticals[0]}"
                
        # Normalize score to 0-1 range to match sample submission format
        normalized_score = round(final_score / 100.0, 4)

        results_data.append({
            "candidate_id": cid,
            "score": normalized_score,
            "reasoning": reasoning.strip()
        })

    # Sort and select top N
    results_df = pd.DataFrame(results_data)
    results_df.sort_values(by=["score", "candidate_id"], ascending=[False, True], inplace=True)
    top_candidates = results_df.head(top_n).copy()
    
    # Add rank
    top_candidates["rank"] = range(1, len(top_candidates) + 1)
    
    print(f"\nTop-{top_n} score range: {top_candidates['score'].min():.4f} - {top_candidates['score'].max():.4f}")
    
    return top_candidates.to_dict(orient="records")


def write_submission(results: list, output_path: str):
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_id", "rank", "score", "reasoning"], extrasaction='ignore')
        writer.writeheader()
        for row in results:
            writer.writerow(row)
    print(f"\nSubmission written to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Rank candidates for the JD")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--out", default="./submission.csv", help="Output CSV path")
    parser.add_argument("--data-dir", default="./data", help="Directory containing pre-computed artifacts")
    parser.add_argument("--top-n", type=int, default=100, help="Number of top candidates to select")
    args = parser.parse_args()

    start_time = time.time()

    jd_text = JD_EMBEDDING_TEXT

    evidence_df, embeddings, jd_embedding, embedding_ids, evidence_embeddings, evidence_metadata = load_precomputed(args.data_dir)
    
    if evidence_df is None:
        print("ERROR: Pre-computed evidence not found. Run precompute.py first.")
        return

    results = rank_candidates(
        evidence_df, embeddings, jd_embedding, embedding_ids,
        evidence_embeddings, evidence_metadata,
        jd_text, top_n=args.top_n
    )

    write_submission(results, args.out)

    elapsed = time.time() - start_time
    print(f"\nRanking complete in {elapsed:.1f}s ({elapsed/60:.1f}min)")

    # Sanity checks
    print("\n=== Sanity Checks (Top 5) ===")
    for r in results[:5]:
        print(f"\nRank {r['rank']}: {r['candidate_id']} | Score: {r['score']:.4f}")
        try:
            print(f"  {r['reasoning']}")
        except UnicodeEncodeError:
            clean_reasoning = r['reasoning'].replace('✅', '[PASS]').replace('⚠️', '[WARN]')
            print(f"  {clean_reasoning}")

if __name__ == "__main__":
    main()
