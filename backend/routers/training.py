# backend/routers/training.py
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session

from backend.models.database import get_db, Project
from backend.models.schemas import TrainingRequest
from backend.services.train_service import train_service
from backend.services.progress_manager import progress_manager

router = APIRouter(prefix="/training", tags=["training"])


@router.post("/start")
async def start_training(
        request: TrainingRequest,
        background_tasks: BackgroundTasks,
        db: Session = Depends(get_db)
):
    """Start SLM training process"""
    project = db.query(Project).filter(Project.id == request.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    if project.status == "training":
        raise HTTPException(status_code=400, detail="Training already in progress")

    if not project.documents or len(project.documents) == 0:
        raise HTTPException(status_code=400, detail="No documents available for training. Run crawler first.")

    project.status = "training"
    project.current_stage = "Preparing training data"
    project.progress = 0
    db.commit()

    background_tasks.add_task(
        train_service.train_project,
        project_id=project.id,
        epochs=request.epochs,
        learning_rate=request.learning_rate,
        use_dpo=request.use_dpo,
        dpo_negative_strategy=request.dpo_negative_strategy,
        base_model=project.slm_model
    )

    return {
        "message": "Training started",
        "project_id": project.id,
        "base_model": project.slm_model,
        "documents_count": len(project.documents),
        "use_dpo": request.use_dpo,
        "dpo_strategy": request.dpo_negative_strategy
    }


@router.get("/status/{project_id}")
async def get_training_status(project_id: int, db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return {
        "project_id": project.id,
        "status": project.status,
        "progress": project.progress,
        "current_stage": project.current_stage,
        "custom_slm_path": project.custom_slm_path
    }


@router.post("/stop/{project_id}")
async def stop_training(project_id: int, db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    train_service.stop_training(project_id)
    project.status = "idle"
    project.current_stage = "Training stopped by user"
    db.commit()
    return {"message": "Training stop signal sent"}


@router.get("/logs/{project_id}")
async def get_training_logs(project_id: int, lines: int = 100):
    logs = train_service.get_logs(project_id, lines)
    return {"logs": logs}
