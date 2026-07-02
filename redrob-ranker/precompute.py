#!/usr/bin/env python3
"""
Pre-computation Pipeline — extracts Evidence Networks and embeddings.

Runs ONCE offline. Takes candidate data and extracts the Evidence Model, 
computes contradictions, and generates embeddings for fast online matching.

Usage:
    python precompute.py --candidates ./candidates.jsonl --out-dir ./data
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from src.evidence_extractor import build_evidence_model
from src.contradiction_detector import evaluate_confidence
from src.semantic_scorer import build_candidate_text, JD_EMBEDDING_TEXT


def load_candidates(jsonl_path: str):
    """Load candidates from JSONL or JSON array file."""
    candidates = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        first_char = f.read(1)
        f.seek(0)

        if first_char == "[":
            data = json.load(f)
            candidates = data if isinstance(data, list) else [data]
        elif first_char == "{":
            # Check if it's a single dict on one line or multiple jsonl lines
            first_line = f.readline()
            try:
                parsed = json.loads(first_line)
                if "candidate_id" not in parsed and any(k.startswith("CAND_") for k in parsed.keys()):
                    candidates = list(parsed.values())
                else:
                    candidates.append(parsed)
                    for line in f:
                        line = line.strip()
                        if line:
                            candidates.append(json.loads(line))
            except Exception:
                pass
        else:
            for line in tqdm(f, desc="Loading candidates"):
                line = line.strip()
                if line:
                    candidates.append(json.loads(line))
    return candidates


def compute_evidence(candidates: list) -> pd.DataFrame:
    """
    Extract Evidence Network and Confidence for each candidate.
    """
    records = []

    for cand in tqdm(candidates, desc="Extracting Evidence"):
        cid = cand.get("candidate_id", "")
        
        evidence = build_evidence_model(cand)
        confidence, penalties = evaluate_confidence(cand, evidence)
        
        record = {
            "candidate_id": cid,
            "evidence_json": json.dumps(evidence),
            "confidence": confidence,
            "penalties_json": json.dumps(penalties)
        }
        records.append(record)

    df = pd.DataFrame(records)
    df.set_index("candidate_id", inplace=True)
    return df


def compute_embeddings(candidates: list, model_name: str = "all-MiniLM-L6-v2") -> tuple:
    """Compute sentence embeddings for all candidates, the JD, and specific evidence."""
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    print("Building candidate texts and extracting specific evidence...")
    candidate_ids = []
    candidate_texts = []
    
    evidence_texts = []
    evidence_metadata = []

    for cand in tqdm(candidates, desc="Building texts"):
        cid = cand.get("candidate_id", "")
        candidate_ids.append(cid)
        candidate_texts.append(build_candidate_text(cand))
        
        # Extract Projects/Career History
        for job in cand.get("career_history", []):
            title = job.get("title", "")
            desc = job.get("description", "")
            if title or desc:
                text = f"{title}. {desc}".strip()
                if len(text) > 5:
                    evidence_texts.append(text)
                    evidence_metadata.append({
                        "cid": cid,
                        "type": "project",
                        "title": title if title else "Project/Experience"
                    })
                    
        # Extract Skills
        for skill in cand.get("skills", []):
            name = skill.get("name", "")
            if len(name) > 1:
                evidence_texts.append(name)
                evidence_metadata.append({
                    "cid": cid,
                    "type": "skill",
                    "title": name
                })

    print(f"Encoding {len(candidate_texts)} candidate profiles...")
    candidate_embeddings = model.encode(
        candidate_texts,
        batch_size=256,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    print("Encoding JD text...")
    jd_embedding = model.encode(
        [JD_EMBEDDING_TEXT],
        normalize_embeddings=True,
    )[0]
    
    print(f"Encoding {len(evidence_texts)} individual evidence chunks...")
    evidence_embeddings = model.encode(
        evidence_texts,
        batch_size=256,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    return candidate_embeddings, jd_embedding, candidate_ids, evidence_metadata, evidence_embeddings


def main():
    parser = argparse.ArgumentParser(description="Pre-compute Candidate Evidence and Embeddings")
    parser.add_argument("--candidates", required=True, help="Path to candidates.jsonl")
    parser.add_argument("--out-dir", default="./data", help="Output directory")
    parser.add_argument("--skip-embeddings", action="store_true", help="Skip embedding computation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    print(f"Loading candidates from {args.candidates}...")
    candidates = load_candidates(args.candidates)
    print(f"Loaded {len(candidates)} candidates")

    # Extract Evidence
    print("\n--- Extracting Evidence Networks ---")
    evidence_df = compute_evidence(candidates)
    evidence_path = out_dir / "evidence.parquet"
    evidence_df.to_parquet(evidence_path)
    print(f"Saved evidence to {evidence_path}")

    # Compute Embeddings
    if not args.skip_embeddings:
        print("\n--- Computing Embeddings ---")
        candidate_embeddings, jd_embedding, candidate_ids, evidence_metadata, evidence_embeddings = compute_embeddings(candidates)

        embeddings_path = out_dir / "embeddings.npz"
        np.savez_compressed(
            embeddings_path,
            candidate_embeddings=candidate_embeddings,
            jd_embedding=jd_embedding,
            evidence_embeddings=evidence_embeddings
        )

        ids_path = out_dir / "embedding_ids.json"
        with open(ids_path, "w", encoding="utf-8") as f:
            json.dump(candidate_ids, f)
            
        metadata_path = out_dir / "evidence_metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(evidence_metadata, f)

        print(f"Saved embeddings to {embeddings_path}")
        print(f"Saved embedding IDs to {ids_path}")
        print(f"Saved evidence metadata to {metadata_path}")
    else:
        print("\n--- Skipping embeddings ---")

    elapsed = time.time() - start_time
    print(f"\nOffline pre-computation complete in {elapsed:.1f}s ({elapsed/60:.1f}min)")

if __name__ == "__main__":
    main()
