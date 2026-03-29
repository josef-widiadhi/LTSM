# backend/routers/deduplication.py
import hashlib  # FIX: was missing, caused NameError in execute_deduplication
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List

from backend.models.database import get_db, Project, Document
from backend.services.deduplicator import deduplicator
from backend.services.progress_manager import progress_manager

router = APIRouter(prefix="/dedup", tags=["deduplication"])


@router.post("/analyze/{project_id}")
async def analyze_duplicates(project_id: int, db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    documents = [d for d in project.documents if not d.is_duplicate]
    texts = [d.cleaned_content or d.content for d in documents]

    duplicates = deduplicator.find_duplicates(texts)
    clusters = deduplicator.get_clusters(texts)

    duplicate_pairs = []
    for i, j, score in duplicates:
        duplicate_pairs.append({
            "doc_1": {"id": documents[i].id, "url": documents[i].source_url, "preview": texts[i][:200]},
            "doc_2": {"id": documents[j].id, "url": documents[j].source_url, "preview": texts[j][:200]},
            "similarity": round(score, 3)
        })

    return {
        "total_documents": len(documents),
        "duplicate_pairs_found": len(duplicates),
        "clusters": len(clusters),
        "largest_cluster_size": max(len(c) for c in clusters) if clusters else 0,
        "duplicates": duplicate_pairs[:20]
    }


@router.post("/execute/{project_id}")
async def execute_deduplication(
        project_id: int,
        threshold: float = 0.85,
        strategy: str = "remove",
        db: Session = Depends(get_db)
):
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    documents = [d for d in project.documents if not d.is_duplicate]
    texts = [d.cleaned_content or d.content for d in documents]

    await progress_manager.broadcast(project_id, {
        "stage": "deduplicating",
        "progress": 0,
        "message": f"Starting deduplication with threshold {threshold}..."
    })

    original_threshold = deduplicator.threshold
    deduplicator.threshold = threshold

    try:
        if strategy == "merge":
            from backend.services.deduplicator import LLMMerger
            merger = LLMMerger()
            result_texts = deduplicator.merge_similar(texts, merger)
        else:
            result_texts = deduplicator.deduplicate(texts)

        result_hashes = {hashlib.md5(t.encode()).hexdigest() for t in result_texts}

        removed_count = 0
        for i, doc in enumerate(documents):
            doc_hash = hashlib.md5(texts[i].encode()).hexdigest()
            if doc_hash not in result_hashes:
                doc.is_duplicate = True
                doc.keep = False  # FIX: also update keep flag
                removed_count += 1

        db.commit()

        await progress_manager.broadcast(project_id, {
            "stage": "deduplicating",
            "progress": 100,
            "message": f"Deduplication complete. Removed {removed_count} duplicates.",
            "details": {"removed": removed_count, "remaining": len(result_texts)}
        })

        return {
            "strategy": strategy,
            "threshold": threshold,
            "documents_before": len(documents),
            "documents_after": len(result_texts),
            "removed": removed_count
        }

    finally:
        deduplicator.threshold = original_threshold
