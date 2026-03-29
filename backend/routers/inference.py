# backend/routers/inference.py
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import Optional

from backend.models.database import get_db, Project, ChatSession, ChatMessage
from backend.models.schemas import ChatRequest, ChatResponse
from backend.services.inference_service import inference_service
import uuid

router = APIRouter(prefix="/inference", tags=["inference"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, db: Session = Depends(get_db)):
    """Chat with the trained model"""
    project = db.query(Project).filter(Project.id == request.project_id).first()
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    if project.status != "ready" and not project.custom_slm_path:
        raise HTTPException(status_code=400, detail="Model not ready. Complete training first.")

    # Get or create session
    session_id = request.session_id or str(uuid.uuid4())
    session = db.query(ChatSession).filter(
        ChatSession.session_id == session_id
    ).first()

    if not session:
        session = ChatSession(
            project_id=request.project_id,
            session_id=session_id
        )
        db.add(session)
        db.commit()
        db.refresh(session)

    # Get chat history
    history = []
    if session.messages:
        history = [
            {"role": msg.role, "content": msg.content}
            for msg in session.messages[-10:]  # Last 10 messages
        ]

    # Generate response
    try:
        result = await inference_service.generate(
            project=project,
            message=request.message,
            history=history,
            use_rag=request.use_rag,
            use_kg=request.use_kg
        )

        # Save messages
        user_msg = ChatMessage(
            session_id=session.id,
            role="user",
            content=request.message
        )
        db.add(user_msg)

        assistant_msg = ChatMessage(
            session_id=session.id,
            role="assistant",
            content=result["response"],
            sources=result.get("sources", [])
        )
        db.add(assistant_msg)
        db.commit()

        return ChatResponse(
            response=result["response"],
            sources=result.get("sources", []),
            session_id=session_id
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sessions/{project_id}")
async def get_sessions(project_id: int, db: Session = Depends(get_db)):
    """Get chat sessions for a project"""
    sessions = db.query(ChatSession).filter(
        ChatSession.project_id == project_id
    ).all()

    return [
        {
            "session_id": s.session_id,
            "created_at": s.created_at,
            "message_count": len(s.messages)
        }
        for s in sessions
    ]