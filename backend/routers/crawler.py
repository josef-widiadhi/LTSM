# backend/routers/crawler.py
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from typing import List  # FIX: was missing, caused NameError on List[str]

from backend.models.database import get_db, Project, URLSource, Document
from backend.models.schemas import CrawlRequest
from backend.services.crawl_service import crawl_service
from backend.services.ollama_service import ollama_service
from backend.services.progress_manager import progress_manager

router = APIRouter(prefix="/crawler", tags=["crawler"])


@router.post("/suggest/{project_id}")
async def suggest_urls_for_project(project_id: int, db: Session = Depends(get_db)):
    """Use LLM to suggest sources based on project topic (fully dynamic)."""
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    suggestions = await ollama_service.suggest_sources(project.topic, project.llm_model)

    added = []
    for sugg in suggestions:
        url = URLSource(
            project_id=project_id,
            url=sugg['url'],
            title=sugg.get('title', ''),
            priority=sugg.get('priority', 5),
            is_suggested=True,
            status="pending"
        )
        db.add(url)
        added.append(url)

    db.commit()
    for a in added:
        db.refresh(a)

    return {"suggested": len(added), "urls": [{"id": u.id, "url": u.url, "title": u.title} for u in added]}


@router.post("/start")
async def start_crawl(request: CrawlRequest, background_tasks: BackgroundTasks,
                      db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.id == request.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    urls = [u.url for u in project.urls if u.status in ["pending", "error"]]
    if not urls:
        raise HTTPException(status_code=400, detail="No pending URLs to crawl")

    project.status = "crawling"
    project.current_stage = "Initializing crawler"
    project.progress = 0
    db.commit()

    background_tasks.add_task(
        run_crawl_task,
        request.project_id, urls, request.max_pages,
        project.topic, project.llm_model,
        request.deduplicate, request.dedup_threshold, request.use_llm_merge
    )

    return {"message": "Crawling started", "project_id": request.project_id}


async def run_crawl_task(
    project_id: int, urls: List[str], max_pages: int,
    topic: str, llm_model: str,
    deduplicate: bool, dedup_threshold: float, use_llm_merge: bool
):
    from backend.models.database import SessionLocal
    db = SessionLocal()

    # Apply threshold from request
    crawl_service.deduplicator.threshold = dedup_threshold

    try:
        async for update in crawl_service.crawl_project(
            project_id, urls, max_pages,
            topic=topic, llm_model=llm_model,
            db_session=db, deduplicate=deduplicate, use_llm_merge=use_llm_merge
        ):
            if update['stage'] == 'complete':
                project = db.query(Project).filter(Project.id == project_id).first()

                for doc in update['documents']:
                    db_doc = Document(
                        project_id=project_id,
                        source_url=doc['url'],
                        content=doc['content'],
                        cleaned_content=doc['content'][:5000],
                        validation_score=doc.get('validation_score', 5.0),
                        keep=doc.get('keep', True),  # FIX: persist keep flag
                        metadata_json={
                            'title': doc.get('title', ''),
                            'validation': doc.get('validation', {})
                        }
                    )
                    db.add(db_doc)

                crawled_urls = {d['url'] for d in update['documents']}
                for url_obj in project.urls:
                    if url_obj.url in crawled_urls:
                        url_obj.status = "crawled"

                project.status = "ready"
                project.current_stage = "Crawling complete"
                project.progress = 100
                db.commit()

                await progress_manager.broadcast(project_id, {
                    "stage": "complete",
                    "progress": 100,
                    "message": f"Crawling complete. Saved {len(update['documents'])} documents.",
                    "details": update['stats']
                })

    except Exception as e:
        project = db.query(Project).filter(Project.id == project_id).first()
        if project:
            project.status = "error"
            project.current_stage = f"Error: {str(e)}"
            db.commit()

        await progress_manager.broadcast(project_id, {
            "stage": "error",
            "progress": 0,
            "message": str(e),
            "details": {"error": str(e)}
        })

    finally:
        db.close()
