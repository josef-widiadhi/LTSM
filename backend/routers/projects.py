# backend/routers/projects.py
from fastapi import APIRouter, Depends, HTTPException, WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session
from typing import List
from backend.models.database import get_db, Project, URLSource
from backend.models.schemas import (
    ProjectCreate, ProjectUpdate, ProjectResponse,
    URLSourceCreate, URLSourceUpdate, URLSourceResponse
)
from backend.services.progress_manager import progress_manager

router = APIRouter(prefix="/projects", tags=["projects"])


@router.post("/", response_model=ProjectResponse)
def create_project(project: ProjectCreate, db: Session = Depends(get_db)):
    db_project = Project(**project.dict())
    db.add(db_project)
    db.commit()
    db.refresh(db_project)
    return db_project


@router.get("/", response_model=List[ProjectResponse])
def list_projects(skip: int = 0, limit: int = 100, db: Session = Depends(get_db)):
    return db.query(Project).offset(skip).limit(limit).all()


@router.get("/{project_id}", response_model=ProjectResponse)
def get_project(project_id: int, db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    return project


@router.put("/{project_id}", response_model=ProjectResponse)
def update_project(project_id: int, project_update: ProjectUpdate, db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    for field, value in project_update.dict(exclude_unset=True).items():
        setattr(project, field, value)

    db.commit()
    db.refresh(project)
    return project


@router.delete("/{project_id}")
def delete_project(project_id: int, db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    db.delete(project)
    db.commit()
    return {"message": "Project deleted"}


# URL Management
@router.post("/{project_id}/urls", response_model=URLSourceResponse)
def add_url(project_id: int, url: URLSourceCreate, db: Session = Depends(get_db)):
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    db_url = URLSource(**url.dict(), project_id=project_id)
    db.add(db_url)
    db.commit()
    db.refresh(db_url)
    return db_url


@router.get("/{project_id}/urls", response_model=List[URLSourceResponse])
def list_urls(project_id: int, db: Session = Depends(get_db)):
    return db.query(URLSource).filter(URLSource.project_id == project_id).all()


@router.put("/{project_id}/urls/{url_id}", response_model=URLSourceResponse)
def update_url(project_id: int, url_id: int, url_update: URLSourceUpdate, db: Session = Depends(get_db)):
    url = db.query(URLSource).filter(
        URLSource.id == url_id,
        URLSource.project_id == project_id
    ).first()
    if not url:
        raise HTTPException(status_code=404, detail="URL not found")

    for field, value in url_update.dict(exclude_unset=True).items():
        setattr(url, field, value)

    db.commit()
    db.refresh(url)
    return url


@router.delete("/{project_id}/urls/{url_id}")
def delete_url(project_id: int, url_id: int, db: Session = Depends(get_db)):
    url = db.query(URLSource).filter(
        URLSource.id == url_id,
        URLSource.project_id == project_id
    ).first()
    if not url:
        raise HTTPException(status_code=404, detail="URL not found")

    db.delete(url)
    db.commit()
    return {"message": "URL deleted"}


# WebSocket for progress
@router.websocket("/{project_id}/ws")
async def websocket_endpoint(websocket: WebSocket, project_id: int):
    await progress_manager.connect(project_id, websocket)
    try:
        while True:
            # Keep connection alive, handle ping/pong if needed
            data = await websocket.receive_text()
            if data == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        await progress_manager.disconnect(project_id, websocket)